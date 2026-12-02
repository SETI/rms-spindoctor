"""Tab management for the simulated-image editor.

Owns the object-tab lifecycle: adding bodies / rings / stars via the ``+`` tab,
keeping ``General`` first and ``+`` last, rebuilding the dynamic tabs in sorted
order when the data model changes, deleting tabs, and the range-uniqueness
bookkeeping.
"""

import re
from typing import Any

from PyQt6.QtWidgets import QMessageBox, QWidget

from spindoctor.sim.scene.fields import default_body_name, default_body_range_km, scene_value
from spindoctor.ui.sim_editor.base import SimEditorBase
from spindoctor.ui.sim_editor.body import BodyPanel
from spindoctor.ui.sim_editor.ring import RingFeaturePanel, RingSystemPanel, scene_ring_features
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, scrolled
from spindoctor.ui.sim_editor.star import StarPanel, default_star_name


def _ring_title(features: list[dict[str, Any]], index: int) -> str:
    """A ring feature's tab title: its name, or the positional name the renderer gives it."""
    return str(scene_value(features[index], 'name', f'RING-FEATURE-{index + 1}'))


def _star_title(stars: list[dict[str, Any]], index: int) -> str:
    """A star's tab title: its name, or the positional name the renderer gives it."""
    return str(scene_value(stars[index], 'name', default_star_name(index)))


class TabsMixin(SimEditorBase):
    """Builds and manages the dynamic object tabs."""

    def _ensure_tab_order(self) -> None:
        """Ensure General is first and '+' is last."""
        # Block signals to prevent tab change events during reordering
        self._tabs.blockSignals(True)

        general_idx = -1
        plus_idx = -1
        for i in range(self._tabs.count()):
            text = self._tabs.tabText(i)
            if text == 'General':
                general_idx = i
            elif text == '+':
                plus_idx = i

        # Remember current tab before reordering
        current_idx = self._tabs.currentIndex()
        current_widget = None
        if current_idx >= 0 and current_idx < self._tabs.count():
            current_widget = self._tabs.widget(current_idx)

        # Move General to first if needed
        if general_idx >= 0 and general_idx != 0:
            general_widget = self._tabs.widget(general_idx)
            self._tabs.removeTab(general_idx)
            self._tabs.insertTab(0, general_widget, 'General')
            # Recalculate plus_idx after removal
            for i in range(self._tabs.count()):
                if self._tabs.tabText(i) == '+':
                    plus_idx = i
                    break

        # Move "+" to last if needed
        if plus_idx >= 0 and plus_idx != self._tabs.count() - 1:
            plus_widget = self._tabs.widget(plus_idx)
            self._tabs.removeTab(plus_idx)
            self._tabs.addTab(plus_widget, '+')

        # Restore current tab if it still exists
        if current_widget is not None:
            for i in range(self._tabs.count()):
                if self._tabs.widget(i) == current_widget:
                    self._tabs.setCurrentIndex(i)
                    break

        # Unblock signals
        self._tabs.blockSignals(False)

    def _on_tab_changed(self, index: int) -> None:
        """Track tab changes and intercept switches to the '+' tab."""
        # Ignore invalid indices (can happen during tab rebuilding)
        if index < 0 or index >= self._tabs.count():
            return

        # If signals are blocked, we're in the middle of a programmatic change - don't intercept
        if self._tabs.signalsBlocked():
            # Still track valid tabs for future reference
            tab_text = self._tabs.tabText(index)
            if tab_text != '+':
                self._last_valid_tab_index = index
            return

        tab_text = self._tabs.tabText(index)

        # If switching to the "+" tab, intercept it
        if tab_text == '+':
            # Get the last valid tab index
            prev_tab = self._last_valid_tab_index
            # Ensure it's valid
            if (
                prev_tab < 0
                or prev_tab >= self._tabs.count()
                or self._tabs.tabText(prev_tab) == '+'
            ):
                # Fallback: find the last non-"+", non-General tab, or use General
                prev_tab = 0  # Default to General
                # Start from second-to-last, skip General
                for i in range(self._tabs.count() - 2, 0, -1):
                    if self._tabs.tabText(i) != '+':
                        prev_tab = i
                        break

            # Block signals to prevent recursion
            self._tabs.blockSignals(True)
            # Switch back to the previous tab immediately (before showing dialog)
            self._tabs.setCurrentIndex(prev_tab)
            self._tabs.blockSignals(False)

            # Now show the dialog
            result = self._add_tab_dialog()
            # If canceled, we've already switched back, so we're done
            # If successful, the new tab will be created and automatically selected
            if not result and (
                prev_tab >= 0
                and prev_tab < self._tabs.count()
                and self._tabs.tabText(prev_tab) != '+'
            ):
                # Make sure we're still on the previous tab (should already be, but be explicit)
                self._tabs.blockSignals(True)
                self._tabs.setCurrentIndex(prev_tab)
                self._tabs.blockSignals(False)
        else:
            # This is a valid tab, remember it
            self._last_valid_tab_index = index

    def _on_tab_bar_clicked(self, index: int) -> None:
        """Track tab-bar clicks; interception happens in _on_tab_changed."""
        # This is just for tracking - the actual interception happens in _on_tab_changed
        pass

    def _add_tab_dialog(self) -> bool:
        """Show dialog to add object. Returns True if object was added, False if canceled."""
        msg = QMessageBox(self)
        msg.setWindowTitle('Add object')
        msg.setText('Add what type of model?')
        body_btn = msg.addButton('Body', QMessageBox.ButtonRole.AcceptRole)
        ring_btn = msg.addButton('Ring', QMessageBox.ButtonRole.AcceptRole)
        star_btn = msg.addButton('Star', QMessageBox.ButtonRole.AcceptRole)
        msg.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        clicked = msg.clickedButton()
        if clicked == body_btn:
            self._add_body_tab()
            return True
        elif clicked == star_btn:
            self._add_star_tab()
            return True
        elif clicked == ring_btn:
            self._add_ring_tab()
            return True
        else:
            return False

    def _find_unique_name(self, base_name: str) -> str:
        """Find a unique name by incrementing the number suffix if needed.

        Checks bodies, stars, and ring_system features to ensure the name is
        unique.
        """
        # Collect all existing names (case-insensitive)
        existing_names = set()
        for body_idx, body in enumerate(self.sim_params.get('bodies', [])):
            existing_names.add(str(scene_value(body, 'name', default_body_name(body_idx))).lower())
        for star in self.sim_params.get('stars', []):
            existing_names.add(str(scene_value(star, 'name', '')).lower())
        for feature in scene_ring_features(self.sim_params):
            existing_names.add(str(scene_value(feature, 'name', '')).lower())

        # Try the base name first
        if base_name.lower() not in existing_names:
            return base_name

        # Extract base prefix and number if present
        match = re.match(r'^(.+?)(\d+)$', base_name)
        if match:
            prefix = match.group(1)
            start_num = int(match.group(2))
        else:
            # No number suffix, add one
            prefix = base_name
            start_num = 1

        # Increment until we find a unique name
        num = start_num + 1
        while True:
            candidate = f'{prefix}{num}'
            if candidate.lower() not in existing_names:
                return candidate
            num += 1

    def _add_body_tab(self, params: dict[str, Any] | None = None) -> None:
        """Append a body to the data model and select its new tab."""
        if params is None:
            default_name = f'Body{len(self.sim_params["bodies"]) + 1}'
            unique_name = self._find_unique_name(default_name)
            # A new body sets its name, a range that orders it apart from the other
            # objects, and the required semi-axes; every other key is left out.
            p = {
                'name': unique_name,
                'range_km': self._find_unique_range(),
                'semi_a_px': 50.0,
                'semi_b_px': 40.0,
            }
        else:
            p = params
        idx = len(self.sim_params['bodies'])
        self.sim_params['bodies'].append(p)
        # Rebuild tabs to ensure consistency and proper ordering
        self._rebuild_dynamic_tabs()
        # Find and select the newly added tab
        tab_idx = self._find_tab_by_properties('body', idx)
        if tab_idx is not None:
            self._tabs.setCurrentIndex(tab_idx)
        self._validate_ranges()
        self._updater.request_update()

    def _add_ring_tab(self, params: dict[str, Any] | None = None) -> None:
        """Append a ring_system feature (creating the block) and select its tab."""
        ring_system = self.sim_params.get('ring_system')
        if ring_system is None:
            # A new ring system sets only the opening angles, which it requires.
            ring_system = {'geometry': {'opening_deg_obs': 90.0, 'opening_deg_sun': 90.0}}
            self.sim_params['ring_system'] = ring_system
        features = ring_system.get('features')
        if features is None:
            features = []
            ring_system['features'] = features
        if params is None:
            default_name = f'Ring{len(features) + 1}'
            unique_name = self._find_unique_name(default_name)
            # A new feature sets its name and the keys that a ringlet requires; every
            # other key is left out.
            p = {
                'name': unique_name,
                'kind': 'ringlet',
                'tau': 1.0,
                'width_px': 20.0,
                'orbit': {'a_px': 100.0},
            }
        else:
            p = params
        idx = len(features)
        features.append(p)
        # Rebuild tabs to ensure consistency and proper ordering
        self._rebuild_dynamic_tabs()
        # Find and select the newly added tab
        tab_idx = self._find_tab_by_properties('ring', idx)
        if tab_idx is not None:
            self._tabs.setCurrentIndex(tab_idx)
        self._updater.request_update()

    def _add_star_tab(self, params: dict[str, Any] | None = None) -> None:
        """Append a star to the data model and select its new tab."""
        if params is None:
            default_name = f'Star{len(self.sim_params["stars"]) + 1}'
            unique_name = self._find_unique_name(default_name)
            # A new star sets only its name; every other key is left out.
            p = {'name': unique_name}
        else:
            p = params
        idx = len(self.sim_params['stars'])
        self.sim_params['stars'].append(p)
        # Rebuild tabs to ensure consistency and proper ordering
        self._rebuild_dynamic_tabs()
        # Find and select the newly added tab
        tab_idx = self._find_tab_by_properties('star', idx)
        if tab_idx is not None:
            self._tabs.setCurrentIndex(tab_idx)
        self._updater.request_update()

    def _find_tab_by_properties(self, kind: str, data_index: int) -> int | None:
        """Find tab index by kind and data_index properties.

        Returns the tab index if found, None otherwise.
        """
        for tab_idx in range(self._tabs.count()):
            widget = self._tabs.widget(tab_idx)
            if widget is None:
                continue
            widget_kind = widget.property('kind')
            widget_data_index = widget.property('data_index')
            if (
                widget_kind == kind
                and widget_data_index is not None
                and widget_data_index == data_index
            ):
                return tab_idx
        return None

    def _delete_current_tab(self) -> None:
        """Delete the currently selected tab by looking up its data_index."""
        tab_idx = self._tabs.currentIndex()
        widget = self._tabs.widget(tab_idx)
        if widget is None:
            # No widget at this tab index, nothing to delete
            return
        data_index = widget.property('data_index')
        widget_kind = widget.property('kind')
        if data_index is None or widget_kind is None:
            # Widget doesn't have required properties (e.g., General or "+" tab)
            return
        self._delete_tab_by_index(widget_kind, data_index)

    def _delete_tab_by_index(self, kind: str, data_index: int) -> None:
        """Delete a tab by its kind ('body' or 'star') and data_index."""
        # Use the helper function to find the correct tab
        tab_idx = self._find_tab_by_properties(kind, data_index)
        if tab_idx is None:
            # Tab not found, nothing to delete
            return

        # Verify the widget matches what we expect
        widget = self._tabs.widget(tab_idx)
        if widget is None:
            return
        widget_kind = widget.property('kind')
        widget_data_index = widget.property('data_index')
        if widget_kind != kind or widget_data_index != data_index:
            # Safety check: widget doesn't match what we're looking for
            return

        # Delete from the correct list
        if kind == 'body':
            if 0 <= data_index < len(self.sim_params['bodies']):
                del self.sim_params['bodies'][data_index]
        elif kind == 'ring':
            features = scene_ring_features(self.sim_params)
            ring_system = self.sim_params.get('ring_system', {})
            # The system-level azimuthal / moonlets widgets live on the first
            # feature's tab, so deleting the last feature would strand those
            # authored blocks with no widget to reach them: refuse the
            # deletion and say why until the blocks are removed first.
            if len(features) == 1 and (ring_system.get('azimuthal') or ring_system.get('moonlets')):
                status_bar = self.statusBar()
                if status_bar is not None:
                    status_bar.showMessage(
                        'Cannot delete the last ring feature while system-level '
                        'azimuthal / moonlets blocks exist; disable those blocks first.',
                        8000,
                    )
                return
            if 0 <= data_index < len(features):
                del features[data_index]
            # Deleting the last feature retires the whole block: an empty
            # ring_system renders nothing and only clutters the saved scene.
            # (The guard above means no system-level blocks remain here.)
            if not features:
                self.sim_params.pop('ring_system', None)
        elif kind == 'star':
            if 0 <= data_index < len(self.sim_params['stars']):
                del self.sim_params['stars'][data_index]
        else:
            raise AssertionError(f'Unknown kind: {kind}')

        # Block signals before removing tab to prevent unwanted tab change events
        self._tabs.blockSignals(True)
        self._tabs.removeTab(tab_idx)
        self._tabs.blockSignals(False)

        # Rebuild tabs indices to align with lists
        self._rebuild_dynamic_tabs()
        self._ensure_tab_order()  # Ensure order is correct
        self._validate_ranges()
        self._updater.request_update()

    def _rebuild_dynamic_tabs(self) -> None:
        """Rebuild all object tabs from the data model in sorted order.

        Each replaced body panel is deleted.
        """
        # Save General and "+" tab widgets
        general_widget = None
        plus_widget = None
        for i in range(self._tabs.count()):
            text = self._tabs.tabText(i)
            if text == 'General':
                general_widget = self._tabs.widget(i)
            elif text == '+':
                plus_widget = self._tabs.widget(i)

        # Remember current tab before rebuilding (if it's a valid tab)
        current_idx = self._tabs.currentIndex()
        target_tab_name = None
        if current_idx >= 0 and current_idx < self._tabs.count():
            current_text = self._tabs.tabText(current_idx)
            if current_text not in ('General', 'Optics', 'Artifacts', '+'):
                # Try to identify which body/star this was
                widget = self._tabs.widget(current_idx)
                if widget is not None:
                    widget_kind = widget.property('kind')
                    widget_data_index = widget.property('data_index')
                    if widget_kind == 'body' and widget_data_index is not None:
                        if 0 <= widget_data_index < len(self.sim_params['bodies']):
                            body_name = scene_value(
                                self.sim_params['bodies'][widget_data_index],
                                'name',
                                default_body_name(widget_data_index),
                            )
                            target_tab_name = body_name
                    elif widget_kind == 'ring' and widget_data_index is not None:
                        features = scene_ring_features(self.sim_params)
                        if 0 <= widget_data_index < len(features):
                            target_tab_name = _ring_title(features, widget_data_index)
                    elif widget_kind == 'star' and widget_data_index is not None:
                        if 0 <= widget_data_index < len(self.sim_params['stars']):
                            target_tab_name = _star_title(
                                self.sim_params['stars'], widget_data_index
                            )
                    else:
                        raise AssertionError(f'Unknown kind: {widget_kind}')

        # Block signals during rebuild to prevent tab change handler from firing
        self._tabs.blockSignals(True)

        # Remove all tabs
        while self._tabs.count() > 0:
            self._tabs.removeTab(0)

        # Re-add in correct order: General first, then the fixed Optics and
        # Artifacts tabs, then bodies (sorted by range), then rings (sorted by
        # name), then stars (sorted by name), then "+"
        if general_widget is not None:
            self._tabs.addTab(general_widget, 'General')
        self._tabs.addTab(self._optics_tab, 'Optics')
        self._tabs.addTab(self._artifacts_tab, 'Artifacts')

        # Add body tabs, sorted by range.  If a body's name is unset, use the
        # renderer's default, SIM-BODY-<n>.
        bodies = self.sim_params['bodies']
        body_indices = list(range(len(bodies)))
        body_indices.sort(
            key=lambda i: (
                self._body_range_km(i),
                str(scene_value(bodies[i], 'name', default_body_name(i))).lower(),
            )
        )
        for page in [panel.widget for panel in self._body_panels]:
            page.deleteLater()
        self._body_panels = [self._build_body_panel(i) for i in range(len(bodies))]
        for i in body_indices:
            tab = self._body_panels[i].widget
            tab_name = str(scene_value(bodies[i], 'name', default_body_name(i)))
            self._tabs.addTab(tab, tab_name)

        # Add ring-feature tabs (in feature-list order: the first feature's
        # tab carries the ring system's page, so it stays first)
        for ring_panel in self._ring_panels:
            ring_panel.widget.deleteLater()
        for star_panel in self._star_panels:
            star_panel.widget.deleteLater()
        ring_features = scene_ring_features(self.sim_params)
        self._ring_panels = [self._build_ring_panel(i) for i in range(len(ring_features))]
        self._ring_system_panel = None
        if self._ring_panels:
            self._ring_system_panel = RingSystemPanel(
                scene=lambda: self.sim_params, on_edit=self._on_ring_system_panel_edited
            )
            self._ring_system_panel.load(self.sim_params)
            self._ring_panels[0].pages.addTab(
                scrolled(self._ring_system_panel.widget), 'Ring system'
            )
        for i, panel in enumerate(self._ring_panels):
            self._tabs.addTab(panel.widget, _ring_title(ring_features, i))

        # Add star tabs (sorted by name)
        stars = self.sim_params['stars']
        self._star_panels = [self._build_star_panel(i) for i in range(len(stars))]
        star_indices = sorted(range(len(stars)), key=lambda i: _star_title(stars, i).lower())
        for i in star_indices:
            self._tabs.addTab(self._star_panels[i].widget, _star_title(stars, i))

        # Add "+" tab last
        if plus_widget is not None:
            self._tabs.addTab(plus_widget, '+')
        else:
            # Create if it doesn't exist
            self._add_tab_widget = QWidget()
            self._tabs.addTab(self._add_tab_widget, '+')

        # Restore the previously selected tab if it still exists
        if target_tab_name is not None:
            found = False
            for i in range(self._tabs.count()):
                if self._tabs.tabText(i) == target_tab_name:
                    self._tabs.setCurrentIndex(i)
                    self._last_valid_tab_index = i
                    found = True
                    break
            if not found:
                # Tab was deleted, default to General
                self._tabs.setCurrentIndex(0)
                self._last_valid_tab_index = 0
        else:
            # Default to General tab (index 0)
            self._tabs.setCurrentIndex(0)
            self._last_valid_tab_index = 0

        # Ensure we're on a valid tab (not "+") before unblocking signals
        current_idx = self._tabs.currentIndex()
        if (
            current_idx >= 0
            and current_idx < self._tabs.count()
            and self._tabs.tabText(current_idx) == '+'
        ):
            # Shouldn't happen, but be safe
            self._tabs.setCurrentIndex(0)
            self._last_valid_tab_index = 0

        # Unblock signals - this might emit currentChanged, but we're on General so it's safe
        self._tabs.blockSignals(False)

    def _update_tab_titles(self) -> None:
        """Rebuild tabs to maintain sorted order when names change."""
        # Rebuild tabs to maintain sorted order when names change
        # This ensures bodies and stars are always sorted by name
        self._rebuild_dynamic_tabs()

    def _body_range_km(self, idx: int) -> float:
        """The range the renderer draws the body at ``idx`` with.

        An unset range takes the renderer's default for the body's list position.
        """
        body = self.sim_params['bodies'][idx]
        return float(scene_value(body, 'range_km', default_body_range_km(idx)))

    def _find_unique_range(self) -> float:
        """Find a unique range value by incrementing from 1 until one doesn't exist."""
        existing_ranges = {
            self._body_range_km(idx) for idx in range(len(self.sim_params['bodies']))
        }
        ring_system = self.sim_params.get('ring_system')
        if isinstance(ring_system, dict) and ring_system.get('range_km') is not None:
            existing_ranges.add(float(ring_system['range_km']))

        # Start from 1 and increment until we find a unique range
        candidate = 1.0
        while candidate in existing_ranges:
            candidate += 1.0
        return candidate

    def _validate_ranges(self) -> None:
        """Check for duplicate body ranges and display a warning if found."""
        ranges = [self._body_range_km(idx) for idx in range(len(self.sim_params['bodies']))]
        duplicates = len(ranges) != len(set(ranges))
        self._warning_label.setText('Warning: duplicate body ranges' if duplicates else '')

    def _build_body_panel(self, idx: int) -> BodyPanel:
        """Build and load the panel of the body at ``idx``, tagged for the tab lookups."""

        def scene() -> dict[str, Any]:
            """The scene being edited."""
            return self.sim_params

        def show_message(text: str) -> None:
            """Show a sentence in the status bar."""
            status_bar = self.statusBar()
            if status_bar is not None:
                status_bar.showMessage(text, 8000)

        panel = BodyPanel(
            idx,
            scene=scene,
            on_edit=self._on_body_panel_edited,
            on_delete=lambda edited: self._delete_tab_by_index('body', edited.index),
            on_message=show_message,
        )
        panel.load(self.sim_params)
        panel.widget.setProperty('kind', 'body')
        panel.widget.setProperty('data_index', idx)
        return panel

    def _on_body_panel_edited(self, panel: BodyPanel) -> None:
        """Write an edited body into the scene, retitle its tab, and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        panel.save(self.sim_params)
        tab_idx = self._find_tab_by_properties('body', panel.index)
        if tab_idx is not None:
            body = self.sim_params['bodies'][panel.index]
            self._tabs.setTabText(
                tab_idx, str(scene_value(body, 'name', default_body_name(panel.index)))
            )
        self._validate_ranges()
        self._updater.request_update()

    def _show_status(self, text: str) -> None:
        """Show a sentence in the status bar."""
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage(text, 8000)

    def _build_ring_panel(self, idx: int) -> RingFeaturePanel:
        """Build and load the panel of the ring feature at ``idx``, tagged for the tab
        lookups."""
        panel = RingFeaturePanel(
            idx,
            scene=lambda: self.sim_params,
            on_edit=self._on_ring_panel_edited,
            on_delete=lambda edited: self._delete_tab_by_index('ring', edited.index),
            on_message=self._show_status,
        )
        panel.load(self.sim_params)
        panel.widget.setProperty('kind', 'ring')
        panel.widget.setProperty('data_index', idx)
        return panel

    def _on_ring_panel_edited(self, panel: RingFeaturePanel) -> None:
        """Write an edited ring feature into the scene, retitle its tab, and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        panel.save(self.sim_params)
        tab_idx = self._find_tab_by_properties('ring', panel.index)
        if tab_idx is not None:
            features = scene_ring_features(self.sim_params)
            self._tabs.setTabText(tab_idx, _ring_title(features, panel.index))
        self._updater.request_update()

    def _on_ring_system_panel_edited(self, panel: BlockPanel) -> None:
        """Write the edited ring system's keys into the scene and redraw.

        Parameters:
            panel: The ring system's panel.
        """
        panel.save(self.sim_params)
        self._updater.request_update()

    def _build_star_panel(self, idx: int) -> StarPanel:
        """Build and load the panel of the star at ``idx``, tagged for the tab lookups."""
        panel = StarPanel(
            idx,
            scene=lambda: self.sim_params,
            on_edit=self._on_star_panel_edited,
            on_delete=lambda edited: self._delete_tab_by_index('star', edited.index),
        )
        panel.load(self.sim_params)
        panel.widget.setProperty('kind', 'star')
        panel.widget.setProperty('data_index', idx)
        return panel

    def _on_star_panel_edited(self, panel: StarPanel) -> None:
        """Write an edited star into the scene, retitle its tab, and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        panel.save(self.sim_params)
        tab_idx = self._find_tab_by_properties('star', panel.index)
        if tab_idx is not None:
            self._tabs.setTabText(tab_idx, _star_title(self.sim_params['stars'], panel.index))
        self._updater.request_update()
