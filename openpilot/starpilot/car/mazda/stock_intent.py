from openpilot.starpilot.aol.intent import AolCardIntent, ButtonType, PAUSE_LATERAL


class MazdaStockCardIntent(AolCardIntent):
  default_main_toggle = False
  timed_buttons = (*AolCardIntent.timed_buttons, int(ButtonType.cancel))

  def __init__(self, cp, settings):
    # Card uses this flag to require current Panda feedback for Mazda.
    super().__init__(settings, explicit_latch=True, lkas_button_supported=False)

  def update(self, CS, **kwargs):
    # The shared field carries this frame's request. Never reuse the last one.
    self.allowed_latch = self.settings.enabled and CS.cruiseState.available
    super().update(CS, **kwargs)
    if kwargs.get('native_rejection_ns'):
      self.allowed_latch = False

  def observe_full_engagement(self, CS, **kwargs):
    # ACC engagement cannot arm steering or override an explicit driver pause.
    pass

  def _toggle_lateral(self):
    self._perform(PAUSE_LATERAL)
