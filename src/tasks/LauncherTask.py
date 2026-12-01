from src import GAME_EXE, GAME_NAME, HWND_CLASS, LAUNCHER_EXE
from src.game_path import resolve_launcher_exe_path
from src.tasks.BaseBD2Task import BaseBD2Task


class LauncherTask(BaseBD2Task):
    return_home_after_run = False
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.group_name = "启动"
        self.name = "连接游戏"
        self.visible = False
        self.enable_after_start = False

    def run(self):
        launcher_path = resolve_launcher_exe_path() or "未找到"
        self.log_info(
            f"{GAME_NAME} 启动配置已加载。"
            f"游戏程序={GAME_EXE}，窗口类名={HWND_CLASS}，"
            f"启动器={LAUNCHER_EXE}，启动器路径={launcher_path}。"
        )
        return True
