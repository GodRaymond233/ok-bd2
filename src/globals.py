from pathlib import Path

from ok import Logger, og

logger = Logger.get_logger(__name__)


class Globals:
    """Runtime services created by ok-script after its handler and devices exist."""

    def __init__(self, exit_event):
        # Flush the bounded diagnostic evidence queue during application shutdown.
        exit_event.bind_stop(self)
        from src.diagnostics.runtime import install

        self.diagnostic_evidence = install(Path(__file__).resolve().parents[1])

        from src.game_path import seed_device_manager_launch_path
        from src.tasks.auto_scheduler import install_auto_scheduler

        launch_path = seed_device_manager_launch_path(og.device_manager)
        if launch_path:
            logger.info(f"seed BD2 Starter path {launch_path}")
        install_auto_scheduler(handler=og.handler, exit_event=exit_event)

    def on_show_main_window(self, window):
        from src.compat.starter_wait_ui import StarterWaitDialog
        from src.compat.update_card_ui import bind_updater
        from src.ui.failure_alert import FailureBanner, FailureState
        from src.ui.launch_client_switch import install_client_switch
        from src.ui.task_dialogs import install_task_actions
        from src.ui.task_filter_wrap import install_task_filter_wrap
        from src.ui.task_icons import apply_task_icons

        self.starter_wait = StarterWaitDialog(window)
        apply_task_icons(og.executor)
        install_task_actions(og.executor)
        install_task_filter_wrap(window)
        if not hasattr(self, "failure_state"):
            self.failure_state = FailureState(self.diagnostic_evidence)
        if not window.findChild(FailureBanner):
            window.failure_banner = FailureBanner(window, self.failure_state)
        flow = self.failure_state.report_flow
        for page in (window.run_bar, window.tasks_page, window.failure_banner.daily):
            if page is not None:
                page.setDisabled(bool(flow.session))
                flow.session_active.connect(page.setDisabled)
        bind_updater(window)
        install_client_switch(window)
        if og.config.get("debug"):
            from src.ui.hot_restart import install_hot_restart

            install_hot_restart(window)

    def stop(self):
        self.diagnostic_evidence.stop()
