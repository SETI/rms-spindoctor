"""Expected-outcome panel for the General tab.

The scene-level ``expected`` block declares what the navigator should produce
for the scene: a ``status`` (``success`` / ``failed`` / ``conflicted``), an
optional ``status_reason`` token, and a ``confidence_tier``.  It is test-only
metadata -- the integration suite's assertion machinery reads it, and neither
the image-side renderer nor the navigator sees it.  The panel is a checkable
group: enabling it writes the block (with the required ``status``), unchecking
it removes the block entirely.  The confidence-tier ``(none)`` choice leaves the
tier out (assert the status only).

A ``failed`` or ``conflicted`` status must pin the matching tier (the validator
enforces this at save time); the panel leaves the two combos independent, so an
inconsistent pair is the operator's to reconcile before saving.
"""

from typing import Any

from PyQt6.QtWidgets import QComboBox, QFormLayout, QGroupBox, QLineEdit

from spindoctor.sim.scene.fields import scene_value
from spindoctor.ui.sim_editor.base import SimEditorBase

# The tier combo's visible choices; ``(none)`` leaves the tier out.
_TIER_CHOICES: list[str] = ['high', 'medium', 'low', 'failed', 'conflicted', '(none)']


class ExpectedOutcomeMixin(SimEditorBase):
    """Builds and handles the test-only ``expected`` outcome block."""

    def _build_expected_panel(self, gen_layout: QFormLayout) -> None:
        """Add the Expected-outcome group to the General tab layout.

        Parameters:
            gen_layout: The General tab's form layout.
        """
        expected = self.sim_params.get('expected')
        has_expected = isinstance(expected, dict)
        block: dict[str, Any] = expected if isinstance(expected, dict) else {}
        # Keys the panel has no widgets for (the hand-authored known-error
        # check keys) survive an uncheck/recheck cycle through this stash.
        self._removed_expected_extras: dict[str, object] = {}

        self._expected_group = QGroupBox('Expected outcome (test-only)')
        self._expected_group.setCheckable(True)
        self._expected_group.setChecked(has_expected)
        self._expected_group.setToolTip(
            'The navigation outcome the integration suite asserts; neither the '
            'renderer nor the navigator reads it. Unchecked leaves the key absent.'
        )
        form = QFormLayout(self._expected_group)

        self._expected_status_combo = QComboBox()
        self._expected_status_combo.addItems(['success', 'failed', 'conflicted'])
        status_index = self._expected_status_combo.findText(
            str(scene_value(block, 'status', 'success'))
        )
        if status_index >= 0:
            self._expected_status_combo.setCurrentIndex(status_index)
        self._expected_status_combo.currentTextChanged.connect(self._on_expected_status)
        form.addRow('Status:', self._expected_status_combo)

        self._expected_tier_combo = QComboBox()
        self._expected_tier_combo.addItems(_TIER_CHOICES)
        tier = block.get('confidence_tier')
        tier_text = '(none)' if tier is None else str(tier)
        tier_index = self._expected_tier_combo.findText(tier_text)
        if tier_index >= 0:
            self._expected_tier_combo.setCurrentIndex(tier_index)
        self._expected_tier_combo.currentTextChanged.connect(self._on_expected_tier)
        form.addRow('Confidence tier:', self._expected_tier_combo)

        self._expected_reason_edit = QLineEdit(str(block.get('status_reason') or ''))
        self._expected_reason_edit.setToolTip(
            'Optional status-reason token (a NavStatusReason value); empty leaves the key absent.'
        )
        self._expected_reason_edit.textChanged.connect(self._on_expected_reason)
        form.addRow('Status reason:', self._expected_reason_edit)

        self._expected_group.toggled.connect(self._on_expected_toggled)
        gen_layout.addRow(self._expected_group)

    def _set_tier(self, block: dict[str, Any], text: str) -> None:
        """Write the tier combo's choice into the block; ``(none)`` removes the key.

        Parameters:
            block: The scene's ``expected`` block.
            text: The tier combo's text.
        """
        if text == '(none)':
            block.pop('confidence_tier', None)
        else:
            block['confidence_tier'] = text

    def _on_expected_toggled(self, checked: bool) -> None:
        """Insert or remove the expected block from the scene.

        Keys the panel has no widgets for (the hand-authored known-error
        check, ``known_offset_error_px`` / ``known_offset_error_tol_px``)
        are preserved across an uncheck/recheck cycle rather than being
        rebuilt away: the removed block is remembered and its extra keys
        are re-attached when the group is re-enabled.  A threshold-adjacent
        block (``max_success_error_px``) is re-attached as it was, with no status.
        """
        if checked:
            block: dict[str, Any] = dict(self._removed_expected_extras)
            if 'max_success_error_px' in block:
                # A threshold-adjacent block accepts any status, so the panel adds none.
                self.sim_params['expected'] = block
                self._updater.request_update()
                return
            block['status'] = self._expected_status_combo.currentText()
            self._set_tier(block, self._expected_tier_combo.currentText())
            reason = self._expected_reason_edit.text().strip()
            if reason:
                block['status_reason'] = reason
            else:
                block.pop('status_reason', None)
            self.sim_params['expected'] = block
        else:
            removed = self.sim_params.pop('expected', None)
            if isinstance(removed, dict):
                self._removed_expected_extras = {
                    key: value
                    for key, value in removed.items()
                    if key not in ('status', 'confidence_tier', 'status_reason')
                }
        self._updater.request_update()

    def _on_expected_status(self, text: str) -> None:
        """Update the expected status; a threshold-adjacent block pins none."""
        expected = self.sim_params.get('expected')
        if isinstance(expected, dict) and 'max_success_error_px' not in expected:
            expected['status'] = text
            self._updater.request_update()

    def _on_expected_tier(self, text: str) -> None:
        """Update the expected confidence tier when the block is present."""
        expected = self.sim_params.get('expected')
        if isinstance(expected, dict) and 'max_success_error_px' not in expected:
            self._set_tier(expected, text)
            self._updater.request_update()

    def _on_expected_reason(self, text: str) -> None:
        """Set or clear the expected status-reason token when present."""
        expected = self.sim_params.get('expected')
        if isinstance(expected, dict) and 'max_success_error_px' not in expected:
            reason = text.strip()
            if reason:
                expected['status_reason'] = reason
            else:
                expected.pop('status_reason', None)
            self._updater.request_update()
