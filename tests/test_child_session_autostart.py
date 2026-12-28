import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ok.child_session import host, win_api
from ok.child_session.client import AgentClient

from src.compat.child_session import enable_child_session_delivery_guard


class FakeAction:
    Path = ""
    Arguments = ""
    WorkingDirectory = ""


class FakeActionCollection:
    def __init__(self):
        self.created = []
        self.items = []

    def Create(self, kind):
        self.created.append(kind)
        action = FakeAction()
        self.items.append(action)
        return action

    def Item(self, index):
        return self.items[index - 1]


class FakePrincipal:
    UserId = ""
    LogonType = None
    RunLevel = None


class FakeSettings:
    pass


class FakeTriggers:
    def __init__(self):
        self.created = []
        self.items = []

    def Create(self, kind):
        self.created.append(kind)
        trigger = SimpleNamespace(Enabled=False, UserId="")
        self.items.append(trigger)
        return trigger

    def Item(self, index):
        return self.items[index - 1]


class FakeDefinition:
    def __init__(self):
        self.Principal = FakePrincipal()
        self.Settings = FakeSettings()
        self.Actions = FakeActionCollection()
        self.Triggers = FakeTriggers()


class FakeTask:
    def __init__(self, definition):
        self.Enabled = True
        self.Definition = definition


class FakeRootFolder:
    def __init__(self, registration_error=None):
        self.tasks = {}
        self.registrations = []
        self.deletions = []
        self.registration_error = registration_error

    def RegisterTaskDefinition(self, name, definition, flags, user, password, logon_type):
        if self.registration_error is not None:
            raise self.registration_error
        self.registrations.append((name, definition, flags, user, password, logon_type))
        return self.tasks.setdefault(name, FakeTask(definition))

    def GetTask(self, name):
        return self.tasks[name]

    def DeleteTask(self, name, flags):
        self.deletions.append((name, flags))
        del self.tasks[name]


class FakeTaskService:
    def __init__(self, root):
        self.root = root
        self.new_tasks = []
        self.connections = []

    def Connect(self, *args):
        self.connections.append(args)

    def GetFolder(self, name):
        return self.root

    def NewTask(self, flags):
        self.new_tasks.append(flags)
        return FakeDefinition()


class FakeRegistry:
    def __init__(self, root):
        self.root = root
        self.service = FakeTaskService(root)
        self.dispatch = Mock(return_value=self.service)

    def install(self):
        return (patch("win32com.client.Dispatch", self.dispatch),
                patch("pythoncom.CoInitialize", return_value=None))


class FakeShortcut:
    def __init__(self, path, shell):
        self.Path = path
        self.shell = shell
        self.TargetPath = ""
        self.Arguments = ""
        self.WorkingDirectory = ""
        self.Description = ""

    def Save(self):
        self.shell.saved.append(self)


class FakeWScriptShell:
    def __init__(self):
        self.saved = []

    def CreateShortcut(self, path):
        return FakeShortcut(path, self)


class ChildSessionAutostartTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.already_enabled = getattr(
            host.install_autostart, "_ok_bd2_logon_task", False
        ) is True
        if cls.already_enabled:
            return
        cls.original_host_entries = {
            name: getattr(host, name)
            for name in ("_pythonw", "install_autostart", "remove_autostart",
                         "is_autostart_installed", "agent_script")
        }
        cls.original_request = AgentClient.request
        enable_child_session_delivery_guard()

    @classmethod
    def tearDownClass(cls):
        if cls.already_enabled:
            return
        for name, value in cls.original_host_entries.items():
            setattr(host, name, value)
        AgentClient.request = cls.original_request

    def setUp(self):
        self.enterContext(patch.object(win_api, "is_elevated", return_value=False))
        self.enterContext(patch.object(host, "_remove_legacy_run_entry"))
        self.enterContext(patch.object(host, "_wscript_shell", return_value=FakeWScriptShell()))
        self.enterContext(patch.object(host, "shortcut_path",
                                       return_value=r"C:\Users\tester\Startup\child-session.lnk"))

    def install_backend(self, registration_error=None):
        self.root = FakeRootFolder(registration_error)
        self.registry = FakeRegistry(self.root)
        for context in self.registry.install():
            self.enterContext(context)

    def test_install_registers_login_task_and_keeps_shortcut_fallback(self):
        self.install_backend()
        project = r"C:\Games\ok-bd2"
        shortcut_path = r"C:\Users\tester\Startup\child-session.lnk"
        with patch.object(host, "shortcut_path", return_value=shortcut_path), \
                patch.dict(os.environ, {"USERDOMAIN": "LAB", "USERNAME": "tester"}):
            host.install_autostart(project)

        name = host.autostart_name(project)
        self.registry.dispatch.assert_called_once_with("Schedule.Service")
        self.assertEqual(self.registry.service.connections, [()])
        self.assertEqual(self.registry.service.new_tasks, [0])
        self.assertEqual(len(self.root.registrations), 1)
        task_name, definition, flags, user, password, logon_type = self.root.registrations[0]
        self.assertEqual(task_name, name)
        self.assertEqual(flags, 6)
        self.assertEqual(user, r"LAB\tester")
        self.assertIsNone(password)
        self.assertEqual(logon_type, 3)
        self.assertEqual(definition.Principal.UserId, r"LAB\tester")
        self.assertEqual(definition.Principal.LogonType, 3)
        self.assertEqual(definition.Principal.RunLevel, 0)
        self.assertEqual(definition.Actions.created, [0])
        action = definition.Actions.Item(1)
        self.assertEqual(action.Path, host._pythonw())
        self.assertEqual(action.Arguments, host.autostart_arguments(project))
        self.assertEqual(action.WorkingDirectory, project)
        self.assertEqual(definition.Triggers.created, [9])
        trigger = definition.Triggers.Item(1)
        self.assertTrue(trigger.Enabled)
        self.assertEqual(trigger.UserId, r"LAB\tester")
        settings = definition.Settings
        self.assertTrue(settings.Enabled)
        self.assertTrue(settings.Hidden)
        self.assertTrue(settings.AllowDemandStart)
        self.assertFalse(settings.DisallowStartIfOnBatteries)
        self.assertFalse(settings.StopIfGoingOnBatteries)
        self.assertEqual(settings.MultipleInstances, 0)
        self.assertEqual(settings.ExecutionTimeLimit, "PT0S")

        shell = host._wscript_shell.return_value
        self.assertEqual(len(shell.saved), 1)
        shortcut = shell.saved[0]
        self.assertEqual(shortcut.Path, shortcut_path)
        self.assertEqual(shortcut.TargetPath, host._pythonw())
        self.assertEqual(shortcut.Arguments, host.autostart_arguments(project))
        self.assertEqual(shortcut.WorkingDirectory, project)
        host._remove_legacy_run_entry.assert_called_once_with(project)

    def test_elevated_install_requests_highest_run_level(self):
        self.install_backend()
        with patch.object(win_api, "is_elevated", return_value=True):
            host.install_autostart(r"C:\Games\ok-bd2")
        definition = self.root.registrations[0][1]
        self.assertEqual(definition.Principal.RunLevel, 1)

    def test_scheduler_failure_keeps_shortcut_and_does_not_raise(self):
        self.install_backend(registration_error=RuntimeError("scheduler unavailable"))
        host.install_autostart(r"C:\Games\ok-bd2")
        self.assertEqual(len(host._wscript_shell.return_value.saved), 1)
        self.assertEqual(self.root.registrations, [])

    def test_status_requires_both_working_shortcut_and_matching_enabled_task(self):
        self.install_backend()
        project = r"C:\Games\ok-bd2"
        command = host.autostart_command(project)
        with patch.object(host, "autostart_value", return_value=command):
            self.assertFalse(host.is_autostart_installed(project))
            host.install_autostart(project)
            self.assertTrue(host.is_autostart_installed(project))
            task = self.root.tasks[host.autostart_name(project)]
            task.Enabled = False
            self.assertFalse(host.is_autostart_installed(project))
            task.Enabled = True
            task.Definition.Actions.Item(1).Arguments = "another project"
            self.assertFalse(host.is_autostart_installed(project))
            task.Definition.Actions.Item(1).Arguments = host.autostart_arguments(project)
            del self.root.tasks[host.autostart_name(project)]
            self.assertFalse(host.is_autostart_installed(project))

    def test_status_shortcut_mismatch_does_not_need_scheduler(self):
        self.install_backend()
        with patch.object(host, "autostart_value", return_value="another command"):
            self.assertFalse(host.is_autostart_installed(r"C:\Games\ok-bd2"))
        self.registry.dispatch.assert_not_called()

    def test_remove_deletes_task_and_shortcut_but_missing_task_is_not_fatal(self):
        self.install_backend()
        project = r"C:\Games\ok-bd2"
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "child-session.lnk")
            with patch.object(host, "shortcut_path", return_value=path):
                with open(path, "wb") as shortcut:
                    shortcut.write(b"test shortcut")
                host.install_autostart(project)
                self.assertTrue(host.remove_autostart(project))
                self.assertFalse(os.path.exists(path))
                self.assertEqual(self.root.deletions, [(host.autostart_name(project), 0)])
                with open(path, "wb") as shortcut:
                    shortcut.write(b"test shortcut")
                self.assertTrue(host.remove_autostart(project))
                self.assertFalse(os.path.exists(path))
                self.assertFalse(host.remove_autostart(project))


if __name__ == "__main__":
    unittest.main()
