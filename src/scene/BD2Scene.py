from concurrent.futures import Future
from threading import Thread
from time import monotonic
from types import SimpleNamespace

from ok import BaseScene, Logger
from ok.feature.FeatureSet import resize_image
from ok.task.exceptions import CaptureBusyException

from src.tasks.map_trade.vision import Vision
from src.utils.calibration import HD_720
from src.utils.home_confirmation import read_home_signals

logger = Logger.get_logger(__name__)
IDLE_CAPTURE_SECONDS = 1.0
IDLE_CAPTURE_BACKOFF = (4, 8, 16, 30)
HOME_OBSERVATION_TTL_SECONDS = 5.0
HOME_SAMPLE_INTERVAL_SECONDS = 2.0
TITLE_PROMPT_OCR_THRESHOLD = 0.2
TITLE_PROMPT_STRIP_TARGET_HEIGHT = 360


class BD2Scene(BaseScene):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._logged_in = False
        self._next_home_sample = 0.0
        self._next_idle_capture = 0.0
        self._idle_capture_misses = 0
        self._home_observation = None
        self._pending_home_sample = None
        self._home_revision = 0

    @property
    def at_home(self):
        sample = self._home_observation
        if sample and monotonic() - sample[0] < HOME_OBSERVATION_TTL_SECONDS:
            return sample[1]
        return None

    def record_home(self, confirmed, sampled_at=None):
        self._home_revision += 1
        sampled_at = monotonic() if sampled_at is None else sampled_at
        self._home_observation = sampled_at, confirmed
        self._next_home_sample = sampled_at + HOME_SAMPLE_INTERVAL_SECONDS

    def observe_home(self, executor, frame=None):
        """Publish fresh observations on the executor thread, with one sample in flight."""
        try:
            self._poll_home(executor, frame, monotonic())
        except Exception as error:
            self.record_home(None)
            logger.debug(f"首页监测暂不可用: {error}")

    def _poll_home(self, executor, frame, now):
        pending = self._pending_home_sample
        if (pending and not pending[0].done()) or (not pending and now < self._next_home_sample):
            return
        from src.tasks.trigger.AutoLoginTask import AutoLoginTask, touch_prompt_point

        login = next((t for t in executor.trigger_tasks if isinstance(t, AutoLoginTask)), None)
        if login is None or executor.exit_event.is_set():
            return
        capture = executor.method
        current = executor.current_task
        context = (self._home_revision, login, login._game_window(), login.enabled, capture,
                   current, getattr(current, "start_time", None), executor._get_wake_version())
        if pending:
            future, sampled_context, started = pending
            self._pending_home_sample = None
            if context == sampled_context and now - started < HOME_OBSERVATION_TTL_SECONDS:
                confirmed, sampled_frame, details, title = future.result()
                self.record_home(confirmed, started)
                for key, value in details.items():
                    login.info_set(key, value)
                if confirmed is False and current is None and login.enabled and login._finished:
                    login.check_login_screen(sampled_frame, prompt_visible=title)
                return
        if (
            now < self._next_home_sample
            or capture is None
            or "default" not in executor._ocr_lib
            or (current is None and login.login_pending)
            or (frame is None and now < self._next_idle_capture)
        ):
            return
        self._next_home_sample = now + HOME_SAMPLE_INTERVAL_SECONDS
        future = Future()
        config = dict(login.config)
        threshold = login._home_p95_threshold()

        def sample(image):
            details = {}
            confirmed = None
            title = False
            try:
                if image is None and executor.can_capture():
                    image = self._idle_frame(capture)
                if image is not None:
                    backend = login.ocr_fun("home_observer")

                    def read_boxes(*, frame, target_height, threshold, **_):
                        crop, scale = resize_image(frame, frame.shape[0], target_height)
                        boxes, _all_boxes = backend(None, crop, None, scale, threshold,
                                                    "home_observer")
                        return boxes

                    reader = SimpleNamespace(config=config, ocr=read_boxes,
                                             info_set=details.__setitem__)
                    confirmed = read_home_signals(
                        image, Vision(reader), threshold, "首页监测", reader.info_set,
                    )[0]
                    if any(key.endswith("OCR错误") for key in details):
                        confirmed = None
                    if confirmed is False and current is None and login.enabled and login._finished:
                        height, width = image.shape[:2]
                        strip = image[int(.45 * height):, int(.1 * width):int(.94 * width)]
                        words = read_boxes(
                            frame=strip,
                            threshold=TITLE_PROMPT_OCR_THRESHOLD,
                            target_height=TITLE_PROMPT_STRIP_TARGET_HEIGHT,
                        )
                        if any("touch" in b.name.lower().replace("0", "o") for b in words):
                            boxes = read_boxes(
                                frame=image,
                                threshold=TITLE_PROMPT_OCR_THRESHOLD,
                                target_height=HD_720.height,
                            )
                            title = (not login._prompt_obscured(" ".join(b.name for b in boxes))
                                     and touch_prompt_point(image, boxes) is not None)
            except Exception as error:
                logger.debug(f"首页监测失败: {error}")
            finally:
                future.set_result((confirmed, image, details, title))

        Thread(target=sample, args=(frame.copy() if frame is not None else None,),
               name="BD2HomeObserver", daemon=True).start()
        self._pending_home_sample = future, context, now

    def _idle_frame(self, capture):
        """Bound the idle capture and back off while the game provides no frame."""
        try:
            probe = getattr(type(capture), "get_frame_for_probe", None)
            image = (probe(capture, IDLE_CAPTURE_SECONDS) if probe
                     else capture.get_frame(busy_wait=0))
        except CaptureBusyException:
            return None
        if image is None:
            self._next_idle_capture = monotonic() + IDLE_CAPTURE_BACKOFF[self._idle_capture_misses]
            self._idle_capture_misses = min(
                self._idle_capture_misses + 1, len(IDLE_CAPTURE_BACKOFF) - 1,
            )
        else:
            self._idle_capture_misses = 0
            self._next_idle_capture = 0.0
        return image

    def set_logged_in(self, value: bool = True) -> None:
        self._logged_in = value
