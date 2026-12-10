"""Keep diagnostic allocations from traversing Qt wrappers on worker threads."""

import gc
import threading

from PySide6.QtCore import QCoreApplication, QObject, Qt, QThread, Signal, Slot

_lock = threading.RLock()
_active = 0
_restore_enabled = False
_dispatcher = None
_dispatcher_app = None


class _GuiRestore(QObject):
    requested = Signal()

    def __init__(self, app):
        super().__init__()
        self.requested.connect(self.restore, Qt.QueuedConnection)
        self.moveToThread(app.thread())

    @Slot()
    def restore(self):
        with _lock:
            if not _active and _restore_enabled:
                _restore_gc()


def worker_gc_guard():
    global _active, _restore_enabled
    with _lock:
        if not _active:
            _restore_enabled = _restore_enabled or gc.isenabled()
            gc.disable()
        _active += 1
    # Disable before allocating the context manager itself on the worker.
    return _WorkerGcGuard()


def _restore_gc():
    global _restore_enabled
    _restore_enabled = False
    # Reset the accumulated allocation debt here so the next worker allocation
    # cannot immediately trigger the deferred Qt traversal.
    gc.collect(0)
    gc.enable()


def flush_worker_gc_restore():
    """Synchronously finish a pending GC restore when already on the GUI/main thread."""
    with _lock:
        if not _active and _restore_enabled:
            app = QCoreApplication.instance()
            if app is None or QThread.currentThread() == app.thread():
                _restore_gc()


class _WorkerGcGuard:
    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        global _active, _dispatcher, _dispatcher_app
        with _lock:
            _active -= 1
            if not _active and _restore_enabled:
                app = QCoreApplication.instance()
                if app is None or QThread.currentThread() == app.thread():
                    _restore_gc()
                else:
                    # A context-free singleShot on this worker has no event loop.
                    # The receiver has explicit GUI affinity and survives the job.
                    if _dispatcher is None or _dispatcher_app is not app:
                        _dispatcher = _GuiRestore(app)
                        _dispatcher_app = app
                    _dispatcher.requested.emit()
