!> Region profiling for Fortran, on the same timeline as scope-profiler.
!!
!! Records nanosecond start/end timestamps for named regions and writes them
!! to a trace file that `scope-profiler import-native` turns into the usual
!! HDF5 output, so a Fortran run gets the same summaries, plots and exports as
!! a Python one.
!!
!! The module is deliberately self-contained: pure Fortran 2008 with
!! `iso_c_binding`, no C source to compile, no HDF5, no MPI. Drop the file into
!! a build and link nothing extra.
!!
!! Usage:
!!
!!     use scope_profiler
!!     integer :: solve
!!
!!     call sp_init("profile", rank=my_rank)   ! rank optional, default 0
!!     solve = sp_region("solve")              ! resolve the name once
!!     do step = 1, nsteps
!!        call sp_begin(solve)
!!        ...
!!        call sp_end(solve)
!!     end do
!!     call sp_finalize()
!!
!! `call sp_work(solve, n_cells)` inside an open call reports the work that
!! call did (cells, particles, unknowns), so scope-profiler shows the region's
!! time per unit of work next to its time.
!!
!! `sp_begin_name("solve")` / `sp_end_name("solve")` exist for convenience but
!! look the name up on every call; prefer the handle form in hot loops.
!!
!! Threads: compiled with OpenMP (`-fopenmp`), regions can be recorded inside
!! parallel regions. Every thread records into its own lane, so the hot path
!! takes no lock; `sp_region` may be called from any thread. The trace keeps
!! the thread of every call and a thread table ("main" for the thread that
!! called sp_init, "thread N" for OpenMP thread N, or the name given with
!! `sp_set_thread_name`). Call sp_init, sp_reset, sp_flush, sp_finalize and the
!! statistics functions outside parallel regions. Without OpenMP the module
!! is the same single-threaded code: the OpenMP lines are `!$` comments.
!!
!! Timestamps come from the same OS clock CPython's `time.perf_counter_ns()`
!! uses - `CLOCK_MONOTONIC` on Linux, `CLOCK_UPTIME_RAW` on macOS - so
!! regions recorded here share an epoch with regions recorded by the Python
!! API in the same process tree, and land on one timeline. The right clock is
!! found by probing at run time, so the file is plain Fortran needing no
!! preprocessor and no platform flags.
module scope_profiler
   use, intrinsic :: iso_c_binding, only: c_int, c_long
   use, intrinsic :: iso_fortran_env, only: int32, int64, real64, error_unit
   use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_quiet_nan
   !$ use omp_lib, only: omp_get_thread_num
   implicit none
   private

   public :: sp_init, sp_region, sp_begin, sp_end
   public :: sp_begin_name, sp_end_name, sp_finalize
   public :: sp_num_calls, sp_now_ns, sp_is_active
   public :: sp_flush, sp_reset, sp_get_region_stats, sp_work
   public :: sp_set_thread_name, sp_thread_index, sp_num_threads

   integer, parameter, public :: SP_OK = 0, SP_ERR_INACTIVE = 1, SP_ERR_NO_CLOCK = 2
   integer, parameter, public :: SP_ERR_NO_MEMORY = 3, SP_ERR_IO = 4
   integer, parameter, public :: SP_ERR_UNMATCHED_END = 5, SP_ERR_OPEN_SCOPES = 6
   integer, parameter, public :: SP_ERR_INVALID_ARGUMENT = 7, SP_ERR_DEPTH = 8

   !> Statistics of completed calls, computed only when requested. All times
   !! are nanoseconds; every field is zero when there are no completed calls.
   type, public :: sp_region_stats
      integer(int64) :: calls = 0, total_ns = 0, min_ns = 0, max_ns = 0
   end type sp_region_stats

   !> Longest region name the trace format stores.
   integer, parameter, public :: SP_MAX_NAME = 128

   !> Trace format written by sp_finalize; keep in step with native_trace.py.
   character(len=8), parameter :: SP_MAGIC = "SCOPEPRF"
   integer(int32), parameter :: SP_FORMAT_VERSION = 5

   !> Initial slots per region; the buffers double from here as needed.
   integer, parameter :: SP_INITIAL_CAPACITY = 1024

   !> Deepest recursion of a single region that can be open at once.
   integer, parameter :: SP_MAX_DEPTH = 64

   !> Most threads one session records; calls from further threads are dropped.
   integer, parameter, public :: SP_MAX_THREADS = 1024

   !> Longest thread name the thread table stores.
   integer, parameter, public :: SP_THREAD_NAME = 64

   !> One registered region, shared by every thread.
   type :: region_t
      character(len=SP_MAX_NAME) :: name = ""
      character(len=:), allocatable :: source_file
      integer(int32) :: source_line = -1
   end type region_t

   !> One thread's calls of one region. Only its own thread writes it.
   type :: record_t
      integer(int64), allocatable :: start_times(:)
      integer(int64), allocatable :: end_times(:)
      real(real64), allocatable :: work(:)  !< work per call, NaN if none
      logical :: has_work = .false.        !< whether sp_work was called
      integer(int64) :: ptr = 0            !< slots used
      integer(int64) :: capacity = 0
      integer(int64) :: num_calls = 0
      !> Slots reserved by regions still open, innermost last. A recursive
      !! re-entry reserves its own slot instead of overwriting the outer one.
      integer(int64) :: open_slots(SP_MAX_DEPTH) = 0
      integer :: depth = 0
      ! Rejected entries must consume their own ends, not an outer call's.
      integer :: skipped_depth = 0
   end type record_t

   !> A thread that recorded calls: its row of the thread table and its
   !! records, indexed like `regions`.
   type :: lane_t
      type(record_t), allocatable :: records(:)
      character(len=SP_THREAD_NAME) :: name = ""
      integer(int64) :: ident = -1     !< OpenMP thread number when it joined
      integer(int64) :: start_ns = 0
   end type lane_t

   type :: lane_ref
      type(lane_t), pointer :: p => null()
   end type lane_ref

   type(region_t), allocatable :: regions(:)
   integer :: n_regions = 0
   type(lane_ref) :: lanes(SP_MAX_THREADS)
   integer :: n_lanes = 0
   !> Bumped by sp_init, so a thread's lane from an earlier session is
   !! never reused.
   integer :: session = 0
   integer :: rank_id = 0
   character(len=512) :: output_prefix = "scope_profile"
   logical :: active = .false.

   !> The calling thread's lane (an index into `lanes`, 0 for none) and the
   !! session it belongs to. One copy per OpenMP thread.
   integer :: my_lane = 0
   integer :: my_session = -1
   !$omp threadprivate(my_lane, my_session)

   ! clock_gettime(2). timespec is {time_t tv_sec; long tv_nsec}; both are
   ! 64-bit on every 64-bit Unix we target.
   type, bind(c) :: c_timespec
      integer(c_long) :: tv_sec = 0
      integer(c_long) :: tv_nsec = 0
   end type c_timespec

   interface
      function c_clock_gettime(clk_id, tp) bind(c, name="clock_gettime") result(rc)
         import :: c_int, c_timespec
         integer(c_int), value :: clk_id
         type(c_timespec), intent(out) :: tp
         integer(c_int) :: rc
      end function c_clock_gettime
   end interface

   !> Clock ids to try, in order, stopping at the first the OS accepts.
   !!
   !! 1 is CLOCK_MONOTONIC on Linux, which is what CPython's
   !! perf_counter_ns() reads there. macOS rejects id 1 outright (its
   !! CLOCK_MONOTONIC is 6), and that rejection is exactly what identifies the
   !! platform: 8 is CLOCK_UPTIME_RAW, the clock CPython reads on macOS.
   !! Probing beats a preprocessor #ifdef here because gfortran does not
   !! define __APPLE__, so an #ifdef silently picks the wrong branch.
   integer(c_int), parameter :: SP_CLOCK_CANDIDATES(2) = [1_c_int, 8_c_int]

   !> Resolved on first use; -1 means "not yet probed".
   integer(c_int) :: clock_id = -1_c_int

contains

   !> Nanoseconds on the same clock as Python's time.perf_counter_ns().
   !!
   !! Returns a negative value if no monotonic clock could be resolved, which
   !! sp_init() reports and refuses to profile with - silently handing back 0
   !! would produce a trace full of zero-length regions.
   function sp_now_ns() result(now)
      integer(int64) :: now
      type(c_timespec) :: ts
      integer(c_int) :: rc

      if (clock_id < 0_c_int) call resolve_clock()
      if (clock_id < 0_c_int) then
         now = -1_int64
         return
      end if

      rc = c_clock_gettime(clock_id, ts)
      if (rc /= 0_c_int) then
         now = -1_int64
         return
      end if
      now = int(ts%tv_sec, int64)*1000000000_int64 + int(ts%tv_nsec, int64)
   end function sp_now_ns

   !> Pick the first candidate clock the OS actually supports.
   subroutine resolve_clock()
      type(c_timespec) :: ts
      integer(c_int) :: rc
      integer :: i

      do i = 1, size(SP_CLOCK_CANDIDATES)
         rc = c_clock_gettime(SP_CLOCK_CANDIDATES(i), ts)
         if (rc == 0_c_int) then
            clock_id = SP_CLOCK_CANDIDATES(i)
            return
         end if
      end do
      clock_id = -1_c_int
   end subroutine resolve_clock

   !> Whether sp_init() has been called and regions are being recorded.
   function sp_is_active() result(is_active)
      logical :: is_active
      is_active = active
   end function sp_is_active

   !> Optional status outputs are set on every call. Errors are printed only
   !! when neither output is supplied. Inactive instrumentation stays quiet.
   subroutine report(code, message, stat, errmsg)
      integer, intent(in) :: code
      character(len=*), intent(in) :: message
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg

      if (present(stat)) stat = code
      if (present(errmsg)) errmsg = message
      if (code /= SP_OK .and. code /= SP_ERR_INACTIVE) then
         if (.not. present(stat) .and. .not. present(errmsg)) &
            write (error_unit, '(a)') 'scope_profiler: '//message
      end if
   end subroutine report

   !> Start a fresh session; existing handles and recordings are replaced.
   !! Prefixes longer than 512 characters and negative ranks are rejected.
   !! Call it outside parallel regions; the calling thread becomes "main".
   subroutine sp_init(prefix, rank, stat, errmsg)
      character(len=*), intent(in) :: prefix
      integer, intent(in), optional :: rank
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: ios, i
      character(len=512) :: message

      call report(SP_OK, '', stat, errmsg)
      if (len_trim(prefix) > len(output_prefix) .or. len_trim(prefix) == 0) then
         call report(SP_ERR_INVALID_ARGUMENT, 'invalid output prefix length', stat, errmsg)
         return
      end if
      if (present(rank)) then
         if (rank < 0) then
            call report(SP_ERR_INVALID_ARGUMENT, 'rank must be nonnegative', stat, errmsg)
            return
         end if
      end if
      active = .false.
      call resolve_clock()
      if (clock_id < 0_c_int) then
         call report(SP_ERR_NO_CLOCK, 'no monotonic clock available', stat, errmsg)
         return
      end if
      if (allocated(regions)) deallocate (regions)
      do i = 1, n_lanes
         deallocate (lanes(i)%p)
      end do
      n_lanes = 0
      n_regions = 0
      session = session + 1
      allocate (regions(16), stat=ios, errmsg=message)
      if (ios /= 0) then
         call report(SP_ERR_NO_MEMORY, trim(message), stat, errmsg)
         return
      end if
      output_prefix = prefix
      rank_id = 0
      if (present(rank)) rank_id = rank
      call attach_lane('main')
      active = .true.
   end subroutine sp_init

   !> Give the calling thread its lane: a row of the thread table and its own
   !! records, so recording takes no lock.
   subroutine attach_lane(name)
      character(len=*), intent(in), optional :: name
      character(len=SP_THREAD_NAME) :: label
      integer(int64) :: thread_num
      integer :: index

      thread_num = 0
      !$ thread_num = int(omp_get_thread_num(), int64)
      if (present(name)) then
         label = name
      else
         label = 'thread '//decimal(thread_num)
      end if
      !$omp critical (scope_profiler_lanes)
      call new_lane(label, thread_num, index)
      !$omp end critical (scope_profiler_lanes)
      my_lane = index
      my_session = session
   end subroutine attach_lane

   !> A nonnegative integer in decimal, without the internal write (and
   !! the runtime's I/O lock) a format would take.
   pure function decimal(value) result(text)
      integer(int64), intent(in) :: value
      character(len=:), allocatable :: text
      integer(int64) :: rest

      rest = max(value, 0_int64)
      text = achar(iachar('0') + int(mod(rest, 10_int64)))
      rest = rest/10
      do while (rest > 0)
         text = achar(iachar('0') + int(mod(rest, 10_int64)))//text
         rest = rest/10
      end do
   end function decimal

   !> The body of attach_lane, in the critical section: 0 when the thread
   !! table is full or memory runs out.
   subroutine new_lane(label, thread_num, index)
      character(len=*), intent(in) :: label
      integer(int64), intent(in) :: thread_num
      integer, intent(out) :: index
      integer :: ios

      index = 0
      if (n_lanes >= SP_MAX_THREADS) return
      allocate (lanes(n_lanes + 1)%p, stat=ios)
      if (ios /= 0) return
      allocate (lanes(n_lanes + 1)%p%records(0), stat=ios)
      if (ios /= 0) then
         deallocate (lanes(n_lanes + 1)%p)
         return
      end if
      lanes(n_lanes + 1)%p%name = label
      lanes(n_lanes + 1)%p%ident = thread_num
      lanes(n_lanes + 1)%p%start_ns = sp_now_ns()
      n_lanes = n_lanes + 1
      index = n_lanes
   end subroutine new_lane

   !> The calling thread's lane, joining the thread table on first use;
   !! null when the table is full.
   function current_lane() result(lane)
      type(lane_t), pointer :: lane

      lane => null()
      if (my_session /= session) call attach_lane()
      if (my_lane > 0) lane => lanes(my_lane)%p
   end function current_lane

   !> Whether `id` is a registered region's handle.
   function valid_handle(id) result(valid)
      integer, intent(in) :: id
      logical :: valid
      integer :: count

      !$omp atomic read
      count = n_regions
      valid = id >= 1 .and. id <= count
   end function valid_handle

   !> The calling thread's record of a registered region `id`. With
   !! `create`, the record table grows if the region was registered after the
   !! thread last looked; without it, a thread that never entered the region
   !! gets null and SP_ERR_UNMATCHED_END. Null also if the thread has no lane
   !! or no memory.
   function lane_record(id, create, stat, errmsg) result(record)
      integer, intent(in) :: id
      logical, intent(in) :: create
      integer, intent(out) :: stat
      character(len=*), intent(out) :: errmsg
      type(record_t), pointer :: record
      type(lane_t), pointer :: lane
      type(record_t), allocatable :: bigger(:)
      integer :: i, ios

      record => null()
      stat = SP_OK
      errmsg = ''
      lane => current_lane()
      if (.not. associated(lane)) then
         stat = SP_ERR_NO_MEMORY
         errmsg = 'thread table full; call dropped'
         return
      end if
      if (id > size(lane%records) .and. .not. create) then
         stat = SP_ERR_UNMATCHED_END
         errmsg = 'no open call of the region on this thread'
         return
      end if
      if (id > size(lane%records)) then
         allocate (bigger(max(id, 2*size(lane%records), 16)), stat=ios, errmsg=errmsg)
         if (ios /= 0) then
            stat = SP_ERR_NO_MEMORY
            return
         end if
         ! Move owned buffers: intrinsic derived-type assignment would copy
         ! them with implicit allocations whose failures cannot be caught.
         do i = 1, size(lane%records)
            bigger(i)%has_work = lane%records(i)%has_work
            bigger(i)%ptr = lane%records(i)%ptr
            bigger(i)%capacity = lane%records(i)%capacity
            bigger(i)%num_calls = lane%records(i)%num_calls
            bigger(i)%open_slots = lane%records(i)%open_slots
            bigger(i)%depth = lane%records(i)%depth
            bigger(i)%skipped_depth = lane%records(i)%skipped_depth
            call move_alloc(lane%records(i)%start_times, bigger(i)%start_times)
            call move_alloc(lane%records(i)%end_times, bigger(i)%end_times)
            call move_alloc(lane%records(i)%work, bigger(i)%work)
         end do
         call move_alloc(bigger, lane%records)
      end if
      record => lane%records(id)
   end function lane_record

   !> Resolve a name once, outside hot loops. Names retain the historical
   !! 128-character truncation, including during lookup. Source metadata is
   !! first-writer-wins, and may be backfilled after registration without it.
   !! Safe to call from several threads at once.
   function sp_region(name, file, line, stat, errmsg) result(id)
      character(len=*), intent(in) :: name
      character(len=*), intent(in), optional :: file
      integer, intent(in), optional :: line
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: id, code
      character(len=512) :: message

      id = 0
      call report(SP_OK, '', stat, errmsg)
      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      !$omp critical (scope_profiler_registry)
      call register_region(name, file, line, id, code, message)
      !$omp end critical (scope_profiler_registry)
      if (code /= SP_OK) call report(code, trim(message), stat, errmsg)
   end function sp_region

   !> The body of sp_region, in the critical section.
   subroutine register_region(name, file, line, id, code, message)
      character(len=*), intent(in) :: name
      character(len=*), intent(in), optional :: file
      integer, intent(in), optional :: line
      integer, intent(out) :: id, code
      character(len=*), intent(out) :: message
      integer :: i, candidate, ios
      character(len=SP_MAX_NAME) :: key
      type(region_t), allocatable :: bigger(:)

      id = 0
      code = SP_OK
      message = ''
      key = name
      candidate = find_region(key)
      if (candidate == 0) candidate = n_regions + 1
      if (candidate > size(regions)) then
         allocate (bigger(2*size(regions)), stat=ios, errmsg=message)
         if (ios /= 0) then
            code = SP_ERR_NO_MEMORY
            return
         end if
         do i = 1, n_regions
            bigger(i)%name = regions(i)%name
            bigger(i)%source_line = regions(i)%source_line
            call move_alloc(regions(i)%source_file, bigger(i)%source_file)
         end do
         call move_alloc(bigger, regions)
      end if
      if (present(file)) then
         if (len_trim(file) > 0 .and. .not. allocated(regions(candidate)%source_file)) then
            allocate (character(len=len_trim(file)) :: regions(candidate)%source_file, stat=ios, errmsg=message)
            if (ios /= 0) then
               code = SP_ERR_NO_MEMORY
               return
            end if
            regions(candidate)%source_file(:) = trim(file)
            if (present(line)) then
               if (line >= 0) regions(candidate)%source_line = int(line, int32)
            end if
         end if
      end if
      regions(candidate)%name = key
      if (candidate > n_regions) then
         !$omp atomic write
         n_regions = candidate
      end if
      id = candidate
   end subroutine register_region

   !> Index of a registered name, 0 if none. Callers hold the registry lock.
   function find_region(key) result(id)
      character(len=SP_MAX_NAME), intent(in) :: key
      integer :: id, i

      id = 0
      do i = 1, n_regions
         if (regions(i)%name == key) then
            id = i
            return
         end if
      end do
   end function find_region

   !> Enter a region. Failed entries consume their matching sp_end without
   !! closing an outer invocation of the same region.
   subroutine sp_begin(id, stat, errmsg)
      integer, intent(in) :: id
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: ios
      integer(int64) :: now, slot
      character(len=512) :: message
      type(record_t), pointer :: r

      if (present(stat)) stat = SP_OK
      if (present(errmsg)) errmsg = ''
      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      if (.not. valid_handle(id)) then
         call report(SP_ERR_INVALID_ARGUMENT, 'invalid region handle', stat, errmsg)
         return
      end if
      r => lane_record(id, .true., ios, message)
      if (.not. associated(r)) then
         call report(ios, trim(message), stat, errmsg)
         return
      end if
      if (r%depth >= SP_MAX_DEPTH .or. r%skipped_depth > 0) then
         r%skipped_depth = r%skipped_depth + 1
         call report(SP_ERR_DEPTH, 'region nesting limit exceeded or enclosing entry failed', stat, errmsg)
         return
      end if
      if (r%ptr >= r%capacity) then
         call grow(r, ios, message)
         if (ios /= SP_OK) then
            r%skipped_depth = r%skipped_depth + 1
            call report(ios, trim(message), stat, errmsg)
            return
         end if
      end if
      now = sp_now_ns()
      if (now < 0) then
         r%skipped_depth = r%skipped_depth + 1
         call report(SP_ERR_NO_CLOCK, 'cannot read monotonic clock', stat, errmsg)
         return
      end if
      slot = r%ptr + 1
      r%ptr = slot
      r%num_calls = r%num_calls + 1
      r%depth = r%depth + 1
      r%open_slots(r%depth) = slot
      r%start_times(slot) = now
      r%end_times(slot) = -1_int64
      r%work(slot) = ieee_value(0.0_real64, ieee_quiet_nan)
   end subroutine sp_begin

   !> Report the work done by the calling thread's innermost open call of a
   !! region (cells, particles, unknowns), for its time per unit of work.
   !! Calling it again before sp_end replaces the value.
   subroutine sp_work(id, amount, stat, errmsg)
      integer, intent(in) :: id
      real(real64), intent(in) :: amount
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: ios
      character(len=512) :: message
      type(record_t), pointer :: r

      if (present(stat)) stat = SP_OK
      if (present(errmsg)) errmsg = ''
      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      if (.not. valid_handle(id)) then
         call report(SP_ERR_INVALID_ARGUMENT, 'invalid region handle', stat, errmsg)
         return
      end if
      r => lane_record(id, .false., ios, message)
      if (.not. associated(r)) then
         call report(ios, trim(message), stat, errmsg)
         return
      end if
      if (r%depth <= 0) then
         call report(SP_ERR_UNMATCHED_END, 'sp_work outside an open call of the region', stat, errmsg)
         return
      end if
      r%work(r%open_slots(r%depth)) = amount
      r%has_work = .true.
   end subroutine sp_work

   !> Leave the calling thread's innermost open call of a region. No
   !! statistics are accumulated on this hot path.
   subroutine sp_end(id, stat, errmsg)
      integer, intent(in) :: id
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: ios
      integer(int64) :: slot, now
      character(len=512) :: message
      type(record_t), pointer :: r

      if (present(stat)) stat = SP_OK
      if (present(errmsg)) errmsg = ''
      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      if (.not. valid_handle(id)) then
         call report(SP_ERR_INVALID_ARGUMENT, 'invalid region handle', stat, errmsg)
         return
      end if
      r => lane_record(id, .false., ios, message)
      if (.not. associated(r)) then
         call report(ios, trim(message), stat, errmsg)
         return
      end if
      if (r%skipped_depth > 0) then
         r%skipped_depth = r%skipped_depth - 1
         return
      end if
      if (r%depth <= 0) then
         call report(SP_ERR_UNMATCHED_END, 'sp_end without a matching sp_begin', stat, errmsg)
         return
      end if
      slot = r%open_slots(r%depth)
      r%depth = r%depth - 1
      now = sp_now_ns()
      if (now < 0) then
         call report(SP_ERR_NO_CLOCK, 'cannot read monotonic clock; call dropped', stat, errmsg)
         return
      end if
      r%end_times(slot) = now
   end subroutine sp_end

   subroutine sp_begin_name(name, stat, errmsg)
      character(len=*), intent(in) :: name
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: id, code
      character(len=512) :: message

      id = sp_region(name, stat=code, errmsg=message)
      if (code /= SP_OK) then
         call report(code, trim(message), stat, errmsg)
         return
      end if
      call sp_begin(id, stat, errmsg)
   end subroutine sp_begin_name

   subroutine sp_end_name(name, stat, errmsg)
      character(len=*), intent(in) :: name
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: id
      character(len=SP_MAX_NAME) :: key

      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      key = name
      !$omp critical (scope_profiler_registry)
      id = find_region(key)
      !$omp end critical (scope_profiler_registry)
      if (id == 0) then
         call report(SP_ERR_UNMATCHED_END, 'sp_end_name without a matching sp_begin', stat, errmsg)
         return
      end if
      call sp_end(id, stat, errmsg)
   end subroutine sp_end_name

   !> Name the calling thread in the thread table (default: "main" for the
   !! thread that called sp_init, "thread N" for OpenMP thread N).
   subroutine sp_set_thread_name(name, stat, errmsg)
      character(len=*), intent(in) :: name
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      type(lane_t), pointer :: lane

      call report(SP_OK, '', stat, errmsg)
      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      lane => current_lane()
      if (.not. associated(lane)) then
         call report(SP_ERR_NO_MEMORY, 'thread table full', stat, errmsg)
         return
      end if
      lane%name = name
   end subroutine sp_set_thread_name

   !> The calling thread's row in the thread table (from 0, as the output's
   !! thread ids count), joining it if needed; -1 when inactive or full.
   function sp_thread_index() result(index)
      integer :: index

      index = -1
      if (.not. active) return
      if (my_session /= session) call attach_lane()
      index = my_lane - 1
   end function sp_thread_index

   !> Number of threads that have joined the thread table this session.
   !! Read it outside parallel regions.
   function sp_num_threads() result(count)
      integer :: count
      count = n_lanes
   end function sp_num_threads

   !> Successful entries over all threads, including still-open calls.
   !! Readable after finalize; read it outside parallel regions.
   function sp_num_calls(id) result(calls)
      integer, intent(in) :: id
      integer(int64) :: calls
      integer :: l

      calls = 0_int64
      if (.not. allocated(regions)) return
      if (id < 1 .or. id > n_regions) return
      do l = 1, n_lanes
         if (id > size(lanes(l)%p%records)) cycle
         calls = calls + lanes(l)%p%records(id)%num_calls
      end do
   end function sp_num_calls

   !> Compute inclusive duration statistics over all threads in O(recorded
   !! calls), ignoring open/dropped calls. Also readable after finalization.
   !! Call it outside parallel regions.
   subroutine sp_get_region_stats(id, stats, stat, errmsg)
      integer, intent(in) :: id
      type(sp_region_stats), intent(out) :: stats
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer(int64) :: j, duration
      integer :: l

      stats = sp_region_stats()
      call report(SP_OK, '', stat, errmsg)
      if (.not. allocated(regions)) then
         call report(SP_ERR_INACTIVE, 'profiler has not been initialized', stat, errmsg)
         return
      end if
      if (id < 1 .or. id > n_regions) then
         call report(SP_ERR_INVALID_ARGUMENT, 'invalid region handle', stat, errmsg)
         return
      end if
      do l = 1, n_lanes
         if (id > size(lanes(l)%p%records)) cycle
         associate (r => lanes(l)%p%records(id))
            do j = 1, r%ptr
               if (r%end_times(j) < 0) cycle
               duration = r%end_times(j) - r%start_times(j)
               if (stats%calls == 0) stats%min_ns = duration
               stats%calls = stats%calls + 1
               stats%total_ns = stats%total_ns + duration
               stats%min_ns = min(stats%min_ns, duration)
               stats%max_ns = max(stats%max_ns, duration)
            end do
         end associate
      end do
   end subroutine sp_get_region_stats

   !> Whether any thread has a call of any region open (or a failed entry
   !! not yet ended).
   function any_open() result(is_open)
      logical :: is_open
      integer :: l, i

      is_open = .false.
      do l = 1, n_lanes
         do i = 1, size(lanes(l)%p%records)
            if (lanes(l)%p%records(i)%depth /= 0 .or. &
                lanes(l)%p%records(i)%skipped_depth /= 0) is_open = .true.
         end do
      end do
   end function any_open

   !> Clear measurements, retaining region handles, threads, metadata and
   !! capacity. Refuse without changing anything if any invocation is still
   !! open. Call it outside parallel regions.
   subroutine sp_reset(stat, errmsg)
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: l, i
      call report(SP_OK, '', stat, errmsg)
      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      if (any_open()) then
         call report(SP_ERR_OPEN_SCOPES, 'cannot reset with open regions', stat, errmsg)
         return
      end if
      do l = 1, n_lanes
         do i = 1, size(lanes(l)%p%records)
            lanes(l)%p%records(i)%ptr = 0
            lanes(l)%p%records(i)%num_calls = 0
            lanes(l)%p%records(i)%has_work = .false.
         end do
      end do
   end subroutine sp_reset

   !> Allocate the buffers before replacing any, preserving old data on
   !! failure. Only used when a buffer fills.
   subroutine grow(r, stat, errmsg)
      type(record_t), intent(inout) :: r
      integer, intent(out) :: stat
      character(len=*), intent(out) :: errmsg
      integer :: ios
      integer(int64) :: capacity, used
      integer(int64), allocatable :: starts(:), ends(:)
      real(real64), allocatable :: work(:)

      stat = SP_OK
      errmsg = ''
      capacity = max(int(SP_INITIAL_CAPACITY, int64), 2_int64*r%capacity)
      allocate (starts(capacity), ends(capacity), work(capacity), stat=ios, errmsg=errmsg)
      if (ios /= 0) then
         stat = SP_ERR_NO_MEMORY
         return
      end if
      used = r%ptr
      work = ieee_value(0.0_real64, ieee_quiet_nan)
      if (used > 0) then
         starts(1:used) = r%start_times(1:used)
         ends(1:used) = r%end_times(1:used)
         work(1:used) = r%work(1:used)
      end if
      call move_alloc(starts, r%start_times)
      call move_alloc(ends, r%end_times)
      call move_alloc(work, r%work)
      r%capacity = capacity
   end subroutine grow

   !> Completed calls of region `id` over all threads.
   function completed_calls(id) result(completed)
      integer, intent(in) :: id
      integer(int64) :: completed
      integer :: l

      completed = 0
      do l = 1, n_lanes
         if (id > size(lanes(l)%p%records)) cycle
         associate (r => lanes(l)%p%records(id))
            completed = completed + count(r%end_times(1:r%ptr) >= 0, kind=int64)
         end associate
      end do
   end function completed_calls

   !> Gather the completed calls of region `id` from every thread, sorted
   !! by start, with the thread table index of each.
   subroutine gather_region(id, n, starts, ends, works, threads, order, scratch, has_work)
      integer, intent(in) :: id
      integer(int64), intent(out) :: n
      integer(int64), intent(inout) :: starts(:), ends(:), order(:), scratch(:)
      real(real64), intent(inout) :: works(:)
      integer(int32), intent(inout) :: threads(:)
      logical, intent(out) :: has_work
      integer(int64) :: j
      integer :: l

      n = 0
      has_work = .false.
      do l = 1, n_lanes
         if (id > size(lanes(l)%p%records)) cycle
         associate (r => lanes(l)%p%records(id))
            if (r%has_work) has_work = .true.
            do j = 1, r%ptr
               if (r%end_times(j) < 0) cycle
               n = n + 1
               starts(n) = r%start_times(j)
               ends(n) = r%end_times(j)
               works(n) = r%work(j)
               threads(n) = int(l - 1, int32)
            end do
         end associate
      end do
      call sort_by_start(starts, n, order, scratch)
      scratch(1:n) = starts(order(1:n))
      starts(1:n) = scratch(1:n)
      scratch(1:n) = ends(order(1:n))
      ends(1:n) = scratch(1:n)
      works(1:n) = works(order(1:n))
      threads(1:n) = threads(order(1:n))
   end subroutine gather_region

   !> Stable bottom-up merge sort: `order` lists 1..n by increasing `keys`.
   subroutine sort_by_start(keys, n, order, scratch)
      integer(int64), intent(in) :: keys(:), n
      integer(int64), intent(inout) :: order(:), scratch(:)
      integer(int64) :: width, lo, mid, hi, i, j, k

      do i = 1, n
         order(i) = i
      end do
      width = 1
      do while (width < n)
         lo = 1
         do while (lo <= n)
            mid = min(lo + width - 1, n)
            hi = min(lo + 2*width - 1, n)
            i = lo
            j = mid + 1
            do k = lo, hi
               if (i <= mid .and. j <= hi) then
                  if (keys(order(j)) < keys(order(i))) then
                     scratch(k) = order(j)
                     j = j + 1
                  else
                     scratch(k) = order(i)
                     i = i + 1
                  end if
               else if (i <= mid) then
                  scratch(k) = order(i)
                  i = i + 1
               else
                  scratch(k) = order(j)
                  j = j + 1
               end if
            end do
            lo = lo + 2*width
         end do
         order(1:n) = scratch(1:n)
         width = 2*width
      end do
   end subroutine sort_by_start

   !> Exact statistics of n calls sorted by start: count, total, minimum,
   !! maximum, first and last (the calls that started first and ended last),
   !! earliest start, latest end, then the mean and sum of squared deviations.
   subroutine call_stats(n, starts, ends, fields, moments)
      integer(int64), intent(in) :: n, starts(:), ends(:)
      integer(int64), intent(out) :: fields(8)
      real(real64), intent(out) :: moments(2)
      integer(int64) :: j, latest

      associate (durations => ends(1:n) - starts(1:n))
         latest = maxloc(ends(1:n), dim=1)
         fields = [n, sum(durations), minval(durations), maxval(durations), &
                   durations(1), durations(latest), starts(1), ends(latest)]
         moments(1) = real(fields(2), real64)/real(n, real64)
         moments(2) = 0.0_real64
         do j = 1, n
            moments(2) = moments(2) + (real(durations(j), real64) - moments(1))**2
         end do
      end associate
   end subroutine call_stats

   !> Snapshot all completed calls, without stopping or discarding data.
   !! Replaces the previous snapshot at the same path; not an append or an
   !! atomic checkpoint. Open calls are excluded, including recursive ones.
   !! Call it outside parallel regions.
   subroutine sp_flush(stat, errmsg)
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: unit, i, l, ios, close_ios, name_len, source_len
      integer(int64) :: written_regions, completed, k, max_calls, expected_size, actual_size
      integer(int64) :: fields(8)
      real(real64) :: moments(2)
      integer(int64), allocatable :: starts(:), ends(:), order(:), scratch(:)
      real(real64), allocatable :: works(:)
      integer(int32), allocatable :: threads(:)
      logical :: has_work
      character(len=512) :: message, close_message

      call report(SP_OK, '', stat, errmsg)
      if (.not. active) then
         call report(SP_ERR_INACTIVE, 'profiler is inactive', stat, errmsg)
         return
      end if
      written_regions = 0
      max_calls = 0
      do i = 1, n_regions
         completed = completed_calls(i)
         if (completed > 0) written_regions = written_regions + 1
         max_calls = max(max_calls, completed)
      end do
      ! Scratch allocation happens before opening/truncating the output.
      allocate (starts(max_calls), ends(max_calls), works(max_calls), threads(max_calls), &
                order(max_calls), scratch(max_calls), stat=ios, errmsg=message)
      if (ios /= 0) then
         call report(SP_ERR_NO_MEMORY, trim(message), stat, errmsg)
         return
      end if
      open (newunit=unit, file=trace_path(), access='stream', form='unformatted', &
            status='replace', action='write', iostat=ios, iomsg=message)
      if (ios /= 0) then
         call report(SP_ERR_IO, 'cannot write '//trace_path()//': '//trim(message), stat, errmsg)
         return
      end if
      ! Header, the profiler's cost per call (unknown: -1) and the thread
      ! table: name, then ident, native id (unknown), start, end and CPU time
      ! (both unknown, -1: a thread may still be running).
      expected_size = 36_int64
      write (unit, iostat=ios, iomsg=message) SP_MAGIC, SP_FORMAT_VERSION, int(rank_id, int32), &
         written_regions, -1.0_real64, int(n_lanes, int32)
      do l = 1, n_lanes
         if (ios /= 0) exit
         name_len = len_trim(lanes(l)%p%name)
         expected_size = expected_size + 44_int64 + name_len
         write (unit, iostat=ios, iomsg=message) int(name_len, int32), lanes(l)%p%name(1:name_len), &
            lanes(l)%p%ident, -1_int64, lanes(l)%p%start_ns, -1_int64, -1_int64
      end do
      if (ios == 0) then
         do i = 1, n_regions
            call gather_region(i, k, starts, ends, works, threads, order, scratch, has_work)
            if (k == 0) cycle
            call call_stats(k, starts, ends, fields, moments)
            name_len = len_trim(regions(i)%name)
            source_len = 0
            if (allocated(regions(i)%source_file)) source_len = len(regions(i)%source_file)
            write (unit, iostat=ios, iomsg=message) int(name_len, int32), &
               regions(i)%name(1:name_len), int(source_len, int32)
            if (ios /= 0) exit
            if (source_len > 0) then
               write (unit, iostat=ios, iomsg=message) regions(i)%source_file
               if (ios /= 0) exit
            end if
            ! Source line, an empty tag, the statistics, the events and the
            ! thread of each.
            expected_size = expected_size + 108_int64 + name_len + source_len + 20_int64*k
            write (unit, iostat=ios, iomsg=message) regions(i)%source_line, 0_int32, fields, moments, &
               k, starts(1:k), ends(1:k)
            if (ios /= 0) exit
            if (has_work) then
               expected_size = expected_size + 8_int64*k
               write (unit, iostat=ios, iomsg=message) 1_int32, works(1:k), threads(1:k)
            else
               write (unit, iostat=ios, iomsg=message) 0_int32, threads(1:k)
            end if
            if (ios /= 0) exit
         end do
      end if
      ! Force buffered writes now: some runtimes do not propagate a failed
      ! buffer drain through CLOSE's IOSTAT.
      if (ios == 0) flush (unit, iostat=ios, iomsg=message)
      close (unit, iostat=close_ios, iomsg=close_message)
      if (ios /= 0) then
         call report(SP_ERR_IO, 'cannot write '//trace_path()//': '//trim(message), stat, errmsg)
      else if (close_ios /= 0) then
         call report(SP_ERR_IO, 'cannot close '//trace_path()//': '//trim(close_message), stat, errmsg)
      else
         ! Some runtimes silently accept a partial buffered write (e.g. at
         ! RLIMIT_FSIZE). Check the closed file, not the buffered position.
         inquire (file=trace_path(), size=actual_size, iostat=ios, iomsg=message)
         if (ios /= 0) then
            call report(SP_ERR_IO, 'cannot verify '//trace_path()//': '//trim(message), stat, errmsg)
         else if (actual_size /= expected_size) then
            call report(SP_ERR_IO, 'incomplete trace written to '//trace_path(), stat, errmsg)
         end if
      end if
   end subroutine sp_flush

   !> Save completed calls and stop. Open calls are excluded but completed
   !! recursive children survive. On output failure the session stays active
   !! so the application can fix the cause and retry. Finalization is
   !! idempotent. Call it outside parallel regions.
   subroutine sp_finalize(stat, errmsg)
      integer, intent(out), optional :: stat
      character(len=*), intent(out), optional :: errmsg
      integer :: code
      logical :: has_open
      character(len=512) :: message

      call report(SP_OK, '', stat, errmsg)
      if (.not. active) return
      call sp_flush(code, message)
      if (code /= SP_OK) then
         call report(code, trim(message), stat, errmsg)
         return
      end if
      has_open = any_open()
      active = .false.
      if (has_open) call report(SP_ERR_OPEN_SCOPES, &
         'regions still open at sp_finalize; unfinished calls dropped', stat, errmsg)
   end subroutine sp_finalize

   function trace_path() result(path)
      character(len=:), allocatable :: path
      character(len=32) :: rank_text
      write (rank_text, '(i0.5)') rank_id
      path = trim(output_prefix)//'_rank'//trim(rank_text)//'.spt'
   end function trace_path

end module scope_profiler
