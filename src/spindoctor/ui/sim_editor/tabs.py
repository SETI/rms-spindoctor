"""The object tabs of the simulated-image editor.

The tab bar holds the General, Optics, and Artifacts tabs, then a tab for each body
(nearest first), each ring feature (in the order of the scene's list), and each star (by
name), then the ``+`` tab, which adds an object.  Each object's tab is its panel.  When the
scene's objects change, every object tab is rebuilt from the scene, and each replaced panel
is deleted.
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

# The tabs before the first object tab: General, Optics, and Artifacts.
FIXED_TAB_COUNT = 3
# How long the status bar shows a message from an object panel, in milliseconds.
_STATUS_MESSAGE_MS = 8000


def _body_title(bodies: list[dict[str, Any]], index: int) -> str:
    """A body's tab title: its name, or the positional name given by the renderer."""
    return str(scene_value(bodies[index], 'name', default_body_name(index)))


def _ring_title(features: list[dict[str, Any]], index: int) -> str:
    """A ring feature's tab title: its name, or the positional name given by the renderer."""
    return str(scene_value(features[index], 'name', f'RING-FEATURE-{index + 1}'))


def _star_title(stars: list[dict[str, Any]], index: int) -> str:
    """A star's tab title: its name, or the positional name given by the renderer."""
    return str(scene_value(stars[index], 'name', default_star_name(index)))


class TabsMixin(SimEditorBase):
    """Builds the object tabs, adds and deletes objects, and deletes replaced panels."""

    def _scene_list(self, key: str) -> list[dict[str, Any]]:
        """The scene's list of bodies or stars, empty when the scene leaves the key out.

        Parameters:
            key: ``'bodies'`` or ``'stars'``.
        """
        items = self.sim_params.get(key)
        return items if isinstance(items, list) else []

    def _select_tab(self, index: int) -> None:
        """Show the tab at ``index`` without offering a new object."""
        self._tabs.blockSignals(True)
        self._tabs.setCurrentIndex(index)
        self._tabs.blockSignals(False)
        self._last_valid_tab_index = index

    def _on_tab_changed(self, index: int) -> None:
        """Remember the tab shown, or, for the ``+`` tab, go back and offer a new object."""
        if self._tabs.signalsBlocked() or index < 0:
            return
        if self._tabs.widget(index) is not self._add_tab_widget:
            self._last_valid_tab_index = index
            return
        self._select_tab(self._last_valid_tab_index)
        self._add_tab_dialog()

    def _add_tab_dialog(self) -> None:
        """Ask which kind of object to add, and add it."""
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
        elif clicked == ring_btn:
            self._add_ring_tab()
        elif clicked == star_btn:
            self._add_star_tab()

    def _find_unique_name(self, base_name: str) -> str:
        """A name, ignoring case, that differs from each body's, star's, and ring feature's.

        Parameters:
            base_name: The name to start from; a trailing number counts up until the
                name is free.
        """
        bodies = self._scene_list('bodies')
        taken = {_body_title(bodies, index).lower() for index in range(len(bodies))}
        for item in [*self._scene_list('stars'), *scene_ring_features(self.sim_params)]:
            taken.add(str(scene_value(item, 'name', '')).lower())
        if base_name.lower() not in taken:
            return base_name
        match = re.match(r'^(.+?)(\d+)$', base_name)
        prefix, number = (match.group(1), int(match.group(2))) if match else (base_name, 1)
        number += 1
        while f'{prefix}{number}'.lower() in taken:
            number += 1
        return f'{prefix}{number}'

    def _add_body_tab(self) -> None:
        """Add a body to the scene and show its tab.

        A new body sets its name, a range that orders it apart from the other bodies, and
        the required semi-axes; every other key is left out of the scene.
        """
        bodies = self.sim_params.setdefault('bodies', [])
        bodies.append(
            {
                'name': self._find_unique_name(f'Body{len(bodies) + 1}'),
                'range_km': self._find_unique_range(),
                'semi_a_px': 50.0,
                'semi_b_px': 40.0,
            }
        )
        self._show_objects(selected=('body', len(bodies) - 1))

    def _add_ring_tab(self) -> None:
        """Add a ring feature to the scene, with a ring system if it has none, and show it.

        A new ring system sets only the opening angles, which it requires.  A new feature
        sets its name and the keys required by a ringlet.
        """
        ring_system = self.sim_params.setdefault(
            'ring_system', {'geometry': {'opening_deg_obs': 90.0, 'opening_deg_sun': 90.0}}
        )
        features = ring_system.setdefault('features', [])
        features.append(
            {
                'name': self._find_unique_name(f'Ring{len(features) + 1}'),
                'kind': 'ringlet',
                'tau': 1.0,
                'width_px': 20.0,
                'orbit': {'a_px': 100.0},
            }
        )
        self._show_objects(selected=('ring', len(features) - 1))

    def _add_star_tab(self) -> None:
        """Add a star to the scene and show its tab; the star sets only its name."""
        stars = self.sim_params.setdefault('stars', [])
        stars.append({'name': self._find_unique_name(f'Star{len(stars) + 1}')})
        self._show_objects(selected=('star', len(stars) - 1))

    def _show_objects(self, *, selected: tuple[str, int] | None = None) -> None:
        """Rebuild the object tabs after an object is added or deleted, and redraw.

        Parameters:
            selected: The kind and list index of the object whose tab to show, or None
                to keep the tab shown.
        """
        self._rebuild_dynamic_tabs(selected=selected)
        self._validate_ranges()
        self._updater.request_update()

    def _find_tab_by_properties(self, kind: str, data_index: int) -> int | None:
        """The tab index of an object's panel, or None for an object without a tab.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        for tab_idx in range(FIXED_TAB_COUNT, self._tabs.count()):
            widget = self._tabs.widget(tab_idx)
            if (
                widget is not None
                and widget.property('kind') == kind
                and widget.property('data_index') == data_index
            ):
                return tab_idx
        return None

    def _delete_tab_by_index(self, kind: str, data_index: int) -> None:
        """Delete an object from the scene, and its tab.

        The ring system's azimuthal and moonlet blocks are edited on the first feature's
        tab, so the last feature stays while either is set, and the status bar says why.
        Deleting the last feature removes the ring system.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        if kind == 'ring':
            features = scene_ring_features(self.sim_params)
            ring_system = self.sim_params.get('ring_system', {})
            if len(features) == 1 and (ring_system.get('azimuthal') or ring_system.get('moonlets')):
                self._show_status(
                    'Cannot delete the last ring feature while system-level '
                    'azimuthal / moonlets blocks exist; disable those blocks first.'
                )
                return
            del features[data_index]
            if not features:
                self.sim_params.pop('ring_system', None)
        elif kind in ('body', 'star'):
            del self._scene_list('bodies' if kind == 'body' else 'stars')[data_index]
        else:
            raise AssertionError(f'Unknown kind: {kind}')
        self._show_objects()

    def _rebuild_dynamic_tabs(self, *, selected: tuple[str, int] | None = None) -> None:
        """Rebuild every object tab from the scene, deleting each replaced panel.

        Parameters:
            selected: The kind and list index of the object whose tab to show, or None
                to show the tab with the kind and title of the tab shown before, or else
                the General tab.
        """
        current = self._tabs.currentWidget()
        kept: tuple[Any, str] | None = None
        if selected is None and current is not None and current.property('kind') is not None:
            kept = (current.property('kind'), self._tabs.tabText(self._tabs.currentIndex()))
        self._tabs.blockSignals(True)
        while self._tabs.count() > FIXED_TAB_COUNT + 1:
            self._tabs.removeTab(FIXED_TAB_COUNT)
        replaced = [
            *(panel.widget for panel in self._body_panels),
            *(panel.widget for panel in self._ring_panels),
            *(panel.widget for panel in self._star_panels),
        ]
        for old_page in replaced:
            old_page.deleteLater()
        pages = [*self._build_body_tabs(), *self._build_ring_tabs(), *self._build_star_tabs()]
        index = 0
        for offset, (page, title) in enumerate(pages):
            tab_idx = self._tabs.insertTab(FIXED_TAB_COUNT + offset, page, title)
            kind = page.property('kind')
            if (kind, page.property('data_index')) == selected or (kind, title) == kept:
                index = tab_idx
        self._tabs.blockSignals(False)
        self._select_tab(index)

    def _build_body_tabs(self) -> list[tuple[QWidget, str]]:
        """Build each body's panel, and return its page and title, nearest body first."""
        bodies = self._scene_list('bodies')
        self._body_panels = [self._build_body_panel(i) for i in range(len(bodies))]
        return [(self._body_panels[i].widget, _body_title(bodies, i)) for i in self._body_order()]

    def _body_order(self) -> list[int]:
        """The indices of the bodies, nearest first, then by name."""
        bodies = self._scene_list('bodies')
        return sorted(
            range(len(bodies)),
            key=lambda i: (self._body_range_km(i), _body_title(bodies, i).lower()),
        )

    def _star_order(self) -> list[int]:
        """The indices of the stars, by name."""
        stars = self._scene_list('stars')
        return sorted(range(len(stars)), key=lambda i: _star_title(stars, i).lower())

    def _reorder_kind_tabs(self, kind: str, order: list[int]) -> None:
        """Move the tabs of one kind of object into the given order.

        The tabs move without being rebuilt, so the selected tab and the control being
        edited stay as they are.

        Parameters:
            kind: ``'body'`` or ``'star'``.
            order: The scene-list indices of the objects of that kind, in tab order.
        """
        bar = self._tabs.tabBar()
        first = next(
            (
                i
                for i in range(FIXED_TAB_COUNT, self._tabs.count())
                if self._tabs.widget(i).property('kind') == kind
            ),
            None,
        )
        if first is None:
            return
        for offset, data_index in enumerate(order):
            current = self._find_tab_by_properties(kind, data_index)
            if current is not None and current != first + offset:
                bar.moveTab(current, first + offset)

    def _build_ring_tabs(self) -> list[tuple[QWidget, str]]:
        """Build the panels of the ring features and the ring system, and return the pages.

        The ring system's page sits on the first feature's tab, so the features keep the
        order of the scene's list.
        """
        features = scene_ring_features(self.sim_params)
        self._ring_panels = [self._build_ring_panel(i) for i in range(len(features))]
        self._ring_system_panel = None
        if self._ring_panels:
            self._ring_system_panel = RingSystemPanel(
                scene=lambda: self.sim_params, on_edit=self._on_ring_system_panel_edited
            )
            self._ring_system_panel.load(self.sim_params)
            self._ring_panels[0].pages.addTab(
                scrolled(self._ring_system_panel.widget), 'Ring system'
            )
        return [
            (panel.widget, _ring_title(features, i)) for i, panel in enumerate(self._ring_panels)
        ]

    def _build_star_tabs(self) -> list[tuple[QWidget, str]]:
        """Build each star's panel, and return its page and title, by name."""
        stars = self._scene_list('stars')
        self._star_panels = [self._build_star_panel(i) for i in range(len(stars))]
        return [(self._star_panels[i].widget, _star_title(stars, i)) for i in self._star_order()]

    def _body_range_km(self, idx: int) -> float:
        """The range at which the renderer draws the body at ``idx``.

        An unset range takes the renderer's default for the body's list position.
        """
        body = self._scene_list('bodies')[idx]
        return float(scene_value(body, 'range_km', default_body_range_km(idx)))

    def _find_unique_range(self) -> float:
        """The smallest whole range, from 1 km up, that differs from each body's and the
        ring system's."""
        taken = {self._body_range_km(idx) for idx in range(len(self._scene_list('bodies')))}
        ring_system = self.sim_params.get('ring_system')
        if isinstance(ring_system, dict) and ring_system.get('range_km') is not None:
            taken.add(float(ring_system['range_km']))
        candidate = 1.0
        while candidate in taken:
            candidate += 1.0
        return candidate

    def _validate_ranges(self) -> None:
        """Show a warning above the tabs while two bodies share a range."""
        ranges = [self._body_range_km(idx) for idx in range(len(self._scene_list('bodies')))]
        duplicates = len(ranges) != len(set(ranges))
        self._warning_label.setText('Warning: duplicate body ranges' if duplicates else '')

    def _show_status(self, text: str) -> None:
        """Show a sentence in the status bar."""
        status_bar = self.statusBar()
        if status_bar is not None:
            status_bar.showMessage(text, _STATUS_MESSAGE_MS)

    def _build_body_panel(self, idx: int) -> BodyPanel:
        """Build and load the panel of the body at ``idx``, tagged for the tab lookups."""
        panel = BodyPanel(
            idx,
            scene=lambda: self.sim_params,
            on_edit=self._on_body_panel_edited,
            on_delete=lambda edited: self._delete_tab_by_index('body', edited.index),
            on_message=self._show_status,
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
            self._tabs.setTabText(tab_idx, _body_title(self._scene_list('bodies'), panel.index))
        self._reorder_kind_tabs('body', self._body_order())
        self._validate_ranges()
        self._updater.request_update()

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
            self._tabs.setTabText(tab_idx, _star_title(self._scene_list('stars'), panel.index))
        self._reorder_kind_tabs('star', self._star_order())
        self._updater.request_update()
