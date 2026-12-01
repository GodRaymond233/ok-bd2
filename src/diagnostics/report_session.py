from dataclasses import replace

from src.diagnostics.bundle import MAX_DESCRIPTION_CHARS


class ReportSession:
    """A captured game state stays bound to the task that was paused."""

    def __init__(self, manager, executor, device_manager, evidence, legacy_check):
        self.manager = manager
        self.executor = executor
        self.device_manager = device_manager
        self.evidence = evidence
        self.legacy_check = legacy_check
        self.snapshot = None
        self.task_identity = None
        self.result = None

    def identity(self):
        task = self.executor.current_task
        return id(task), getattr(task, "start_time", None), getattr(task, "enabled", False)

    def record(self, action):
        run = self.snapshot.report_context.get("failure_run") if self.snapshot else None
        self.evidence.report_action(action, run)

    def prepare(self, failure=None):
        if self.snapshot is not None:
            raise ValueError("已有问题现场正在处理")
        context = {"source": "manual"}
        if failure:
            context = {"source": "failure_prompt", "failure_run": failure["run"]}
        identity = self.identity()
        snapshot = self.manager.prepare(executor=self.executor, device_manager=self.device_manager)
        self.task_identity = identity
        self.snapshot = replace(snapshot, report_context=context)
        self.result = None
        self.record("prompt_accepted" if failure else "manual_opened")
        return self.snapshot

    def can_resume(self):
        return bool(self.snapshot and self.snapshot.executor_was_running and self.executor.paused
                    and self.task_identity == self.identity())

    def build(self, description, include_frame):
        if self.snapshot is None:
            raise ValueError("请先记录现场")
        if not 5 <= len(description.strip()) <= MAX_DESCRIPTION_CHARS:
            raise ValueError(f"请填写 5 至 {MAX_DESCRIPTION_CHARS} 字的问题描述")
        if self.result is None:
            self.record("build_started")
            try:
                self.result = self.manager.build_report(
                    self.snapshot, description.strip(), include_screenshot=include_frame,
                )
            except Exception:
                self.record("build_failed")
                raise
            self.record("build_succeeded")
        return self.result

    def finish(self, resume):
        if resume:
            if not self.can_resume():
                raise ValueError("运行状态已改变，请手动继续任务。")
            if message := self.legacy_check():
                raise ValueError(message)
            self.manager.resume(self.snapshot, self.executor)
        if self.snapshot and self.result is None:
            self.record("form_cancelled")
        self.snapshot = None
