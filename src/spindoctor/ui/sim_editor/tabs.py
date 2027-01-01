"""The object tabs of the simulated-image editor.

The tab bar holds the General, Optics, and Artifacts tabs, then a tab for each body
(nearest first), each ring feature (in the order of the scene's list), and each star (by
name), then the ``+`` tab, which adds an object.  Each object's tab is its panel.  When the
scene's objects change, every object tab is rebuilt from the scene, and each replaced panel
is deleted.

:class:`ObjectTabs` owns the tab bar, the warning shown above it, and the panel of every
object.  It reads the edited scene through a callable, since loading a scene replaces it.
"""

import math
import re
from collections.abc import Callable, Sequence
from typing import Any

from PyQt6.QtWidgets import QLabel, QMessageBox, QTabWidget, QWidget

from spindoctor.sim.instruments.resolvers import resolve_frame_rad_per_px
from spindoctor.sim.scene.fields import (
    DEFAULT_BINNING,
    default_body_name,
    default_ring_feature_name,
    default_star_name,
)
from spindoctor.ui.sim_editor.body import BodyPanel, body_ranges_km, new_body_semi_axes_km
from spindoctor.ui.sim_editor.ring import (
    RingFeaturePanel,
    RingSystemPanel,
    ring_planet_choices,
    ring_planet_index,
    scene_ring_features,
)
from spindoctor.ui.sim_editor.scene_panel import BlockPanel, ScenePanel, scrolled
from spindoctor.ui.sim_editor.star import StarPanel


def _body_title(bodies: list[dict[str, Any]], index: int) -> str:
    """A body's tab title: its name, or the positional name given by the renderer."""
    return str(bodies[index].get('name', default_body_name(index)))


def _ring_title(features: list[dict[str, Any]], index: int) -> str:
    """A ring feature's tab title: its name, or the positional name given by the renderer."""
    return str(features[index].get('name', default_ring_feature_name(index)))


def _star_title(stars: list[dict[str, Any]], index: int) -> str:
    """A star's tab title: its name, or the positional name given by the renderer."""
    return str(stars[index].get('name', default_star_name(index)))


def _frame_rad_per_px(scene: dict[str, Any]) -> float:
    """The angle one pixel of the scene's frame spans, in radians, from the scene as it stands.

    Parameters:
        scene: The scene mapping, whose ``instrument`` and ``detector`` blocks may be partial.

    Returns:
        The plate scale times the binning, with the instrument's plate scale when the
        detector block leaves it out.
    """
    detector = scene.get('detector')
    detector = detector if isinstance(detector, dict) else {}
    return resolve_frame_rad_per_px(
        scene.get('instrument'),
        int(detector.get('binning') or DEFAULT_BINNING),
        detector.get('sky_pixel_scale_arcsec'),
    )


class ObjectTabs:
    """The editor's tab bar: builds the object tabs, and adds and deletes objects."""

    def __init__(
        self,
        parent: QWidget,
        *,
        scene: Callable[[], dict[str, Any]],
        fixed_pages: Sequence[tuple[QWidget, str]],
        request_update: Callable[[], None],
        show_message: Callable[[str], None],
        reload_frame_panel: Callable[[], None],
    ) -> None:
        """Build the tab bar with the fixed tabs and the ``+`` tab.

        Parameters:
            parent: The window, the parent of the dialog that offers a new object.
            scene: Returns the edited scene.
            fixed_pages: The page and title of each tab before the first object tab.
            request_update: Asks for a redraw once the edits pause.
            show_message: Shows a sentence in the status bar.
            reload_frame_panel: Shows the scene's top-level keys again in the General
                tab's Frame panel, after the ``planet`` key followed its body.
        """
        self._parent = parent
        self._scene = scene
        self._request_update = request_update
        self._show_message = show_message
        self._reload_frame_panel = reload_frame_panel
        self._fixed_count = len(fixed_pages)
        # The panel of each body, in the order of the scene's bodies list.
        self.body_panels: list[BodyPanel] = []
        # The panel of each ring feature, in the order of the scene's features list, and
        # the ring system's panel, on the first feature's tab.
        self.ring_panels: list[RingFeaturePanel] = []
        self.ring_system_panel: RingSystemPanel | None = None
        # The panel of each star, in the order of the scene's stars list.
        self.star_panels: list[StarPanel] = []
        # The tab shown before the ``+`` tab was chosen, shown again when it is.
        self._last_valid_tab_index = 0
        # The warning shown above the tabs while two bodies share a range.
        self.warning_label = QLabel('')
        self.warning_label.setStyleSheet('color: orange;')
        self.tab_widget = QTabWidget()
        self.tab_widget.setMovable(False)
        for page, title in fixed_pages:
            self.tab_widget.addTab(page, title)
        # The "+" tab, always last, has an empty page: choosing it offers a new object.
        self._add_tab_widget = QWidget()
        self.tab_widget.addTab(self._add_tab_widget, '+')
        self.tab_widget.currentChanged.connect(self._on_tab_changed)

    def object_panels(self) -> list[ScenePanel]:
        """The panel of each body, each ring feature, the ring system, and each star."""
        system = [] if self.ring_system_panel is None else [self.ring_system_panel]
        return [*self.body_panels, *self.ring_panels, *system, *self.star_panels]

    def show_object(self, kind: str, data_index: int) -> None:
        """Show an object's tab, if it has one.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        tab_idx = self.tab_index(kind, data_index)
        if tab_idx is not None:
            self.tab_widget.setCurrentIndex(tab_idx)

    def reload_object(self, kind: str, data_index: int) -> None:
        """Show an object's keys from the scene in its panel, after the object moved.

        A ring feature's position is the ring system's center, so the ring system's
        panel reloads for any ring feature.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        if kind == 'ring':
            if self.ring_system_panel is not None:
                self.ring_system_panel.load(self._scene())
            return
        panels: Sequence[ScenePanel] = self.body_panels if kind == 'body' else self.star_panels
        if 0 <= data_index < len(panels):
            panels[data_index].load(self._scene())

    def reload_dragged(self, kind: str, data_index: int) -> None:
        """Show a dragged object's new position in its panel, and its partner's.

        The ring planet stands at the ring system's center, and a drag of either moves both
        (see ``RenderDisplay.move_selected_by``), so both panels reload.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        self.reload_object(kind, data_index)
        planet = ring_planet_index(self._scene())
        if planet is None:
            return
        if kind == 'ring':
            self.reload_object('body', planet)
        elif kind == 'body' and data_index == planet:
            self.reload_object('ring', 0)

    def _scene_list(self, key: str) -> list[dict[str, Any]]:
        """The scene's list of bodies or stars, empty when the scene leaves the key out.

        Parameters:
            key: ``'bodies'`` or ``'stars'``.
        """
        items = self._scene().get(key)
        return items if isinstance(items, list) else []

    def _select_tab(self, index: int) -> None:
        """Show the tab at ``index`` without offering a new object."""
        self.tab_widget.blockSignals(True)
        self.tab_widget.setCurrentIndex(index)
        self.tab_widget.blockSignals(False)
        self._last_valid_tab_index = index

    def _on_tab_changed(self, index: int) -> None:
        """Remember the tab shown, or, for the ``+`` tab, go back and offer a new object."""
        if self.tab_widget.signalsBlocked() or index < 0:
            return
        if self.tab_widget.widget(index) is not self._add_tab_widget:
            self._last_valid_tab_index = index
            return
        self._select_tab(self._last_valid_tab_index)
        self._add_tab_dialog()

    def _add_tab_dialog(self) -> None:
        """Ask which kind of object to add, and add it."""
        msg = QMessageBox(self._parent)
        msg.setWindowTitle('Add object')
        msg.setText('Add what type of model?')
        body_btn = msg.addButton('Body', QMessageBox.ButtonRole.AcceptRole)
        ring_btn = msg.addButton('Ring', QMessageBox.ButtonRole.AcceptRole)
        star_btn = msg.addButton('Star', QMessageBox.ButtonRole.AcceptRole)
        msg.addButton('Cancel', QMessageBox.ButtonRole.RejectRole)
        msg.exec()
        clicked = msg.clickedButton()
        if clicked == body_btn:
            self.add_body()
        elif clicked == ring_btn:
            self.add_ring()
        elif clicked == star_btn:
            self.add_star()

    def _find_unique_name(self, base_name: str) -> str:
        """A name, ignoring case, that differs from each body's, star's, and ring feature's.

        Parameters:
            base_name: The name to start from; a trailing number counts up until the
                name is free.
        """
        bodies = self._scene_list('bodies')
        taken = {_body_title(bodies, index).lower() for index in range(len(bodies))}
        for item in [*self._scene_list('stars'), *scene_ring_features(self._scene())]:
            taken.add(str(item.get('name', '')).lower())
        if base_name.lower() not in taken:
            return base_name
        match = re.match(r'^(.+?)(\d+)$', base_name)
        prefix, number = (match.group(1), int(match.group(2))) if match else (base_name, 1)
        number += 1
        while f'{prefix}{number}'.lower() in taken:
            number += 1
        return f'{prefix}{number}'

    def add_body(self) -> None:
        """Add a body to the scene and show its tab.

        A new body sets its name, a range that orders it apart from the other bodies, and
        semi-axes of 50 by 40 pixels at that range; every other key is left out of the scene.
        """
        bodies = self._scene().setdefault('bodies', [])
        range_km = self._find_unique_range()
        semi_a_km, semi_b_km = new_body_semi_axes_km(self._scene(), range_km)
        bodies.append(
            {
                'name': self._find_unique_name(f'Body{len(bodies) + 1}'),
                'range_km': range_km,
                'semi_a_km': semi_a_km,
                'semi_b_km': semi_b_km,
            }
        )
        self._show_objects(selected=('body', len(bodies) - 1))

    def add_ring(self) -> None:
        """Add a ring feature to the scene, with a ring system if it has none, and show it.

        A new ring system sets the opening angle toward the observer and a range, both of
        which it requires.  The range puts one ring-plane pixel at about 1 km, rounded to
        0.1 km so that the ring and body range controls both show it exactly and a planet
        can be given the same range.  A new feature sets its name and the keys required by
        a ringlet, a width of 20 km and a semimajor axis of 100 km: about 20 and 100
        ring-plane pixels at that range.
        """
        scene = self._scene()
        ring_system = scene.setdefault(
            'ring_system',
            {
                'geometry': {'opening_deg_obs': 90.0},
                'range_km': round(1.0 / _frame_rad_per_px(scene), 1),
            },
        )
        features = ring_system.setdefault('features', [])
        features.append(
            {
                'name': self._find_unique_name(f'Ring{len(features) + 1}'),
                'kind': 'ringlet',
                'tau': 1.0,
                'width_km': 20.0,
                'orbit': {'a_km': 100.0},
            }
        )
        self._show_objects(selected=('ring', len(features) - 1))

    def add_star(self) -> None:
        """Add a star to the scene and show its tab; the star sets only its name."""
        stars = self._scene().setdefault('stars', [])
        stars.append({'name': self._find_unique_name(f'Star{len(stars) + 1}')})
        self._show_objects(selected=('star', len(stars) - 1))

    def _show_objects(self, *, selected: tuple[str, int] | None = None) -> None:
        """Rebuild the object tabs after an object is added or deleted, and redraw.

        Parameters:
            selected: The kind and list index of the object whose tab to show, or None
                to keep the tab shown.
        """
        self.rebuild(selected=selected)
        self._request_update()

    def tab_index(self, kind: str, data_index: int) -> int | None:
        """The tab index of an object's panel, or None for an object without a tab.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        for tab_idx in range(self._fixed_count, self.tab_widget.count()):
            widget = self.tab_widget.widget(tab_idx)
            if (
                widget is not None
                and widget.property('kind') == kind
                and widget.property('data_index') == data_index
            ):
                return tab_idx
        return None

    def delete_object(self, kind: str, data_index: int) -> None:
        """Delete an object from the scene, and its tab.

        The ring system's azimuthal and moonlet blocks are edited on the first feature's
        tab, so the last feature stays while either is set, and the status bar says why.
        Deleting the last feature removes the ring system.

        Parameters:
            kind: ``'body'``, ``'ring'``, or ``'star'``.
            data_index: The object's index in the scene's list.
        """
        if kind == 'ring':
            features = scene_ring_features(self._scene())
            ring_system = self._scene().get('ring_system', {})
            if len(features) == 1 and (ring_system.get('azimuthal') or ring_system.get('moonlets')):
                self._show_message(
                    'Cannot delete the last ring feature while system-level '
                    'azimuthal / moonlets blocks exist; disable those blocks first.'
                )
                return
            del features[data_index]
            if not features:
                self._scene().pop('ring_system', None)
        elif kind in ('body', 'star'):
            names_before = ring_planet_choices(self._scene()) if kind == 'body' else []
            del self._scene_list('bodies' if kind == 'body' else 'stars')[data_index]
            if kind == 'body':
                self._follow_planets(names_before, data_index)
        else:
            raise AssertionError(f'Unknown kind: {kind}')
        self._show_objects()

    def _follow_planets(self, names_before: list[str], deleted: int | None) -> None:
        """Keep ``ring_system.planet`` and ``planet`` on their bodies after an edit.

        A body's name as validation reads it can change without the operator touching the
        reference: a rename changes it, and a deletion moves every later unnamed body to a
        new generated name.  Each reference follows its body, found by its name in any
        case, as validation finds it.  A reference to the body that was deleted is
        dropped.  The Frame panel then shows the top-level reference as it stands, so a
        later edit of the panel saves it.

        Parameters:
            names_before: The bodies' names, as validation reads them, before the edit.
            deleted: The index of the body just deleted, or None after a rename.
        """
        ring_system = self._scene().get('ring_system')
        holders = [self._scene()]
        if isinstance(ring_system, dict):
            holders.append(ring_system)
        upper_before = [name.upper() for name in names_before]
        for holder in holders:
            reference = holder.get('planet')
            if not isinstance(reference, str) or reference.upper() not in upper_before:
                continue
            position = upper_before.index(reference.upper())
            if deleted is None:
                holder['planet'] = ring_planet_choices(self._scene())[position]
            elif position == deleted:
                del holder['planet']
            else:
                holder['planet'] = ring_planet_choices(self._scene())[
                    position - (position > deleted)
                ]
            if holder is self._scene():
                self._reload_frame_panel()

    def rebuild(self, *, selected: tuple[str, int] | None = None) -> None:
        """Rebuild every object tab from the scene, deleting each replaced panel.

        The warning above the tabs is then shown while two bodies share a range.

        Parameters:
            selected: The kind and list index of the object whose tab to show, or None
                to show the tab with the kind and title of the tab shown before, or else
                the General tab.
        """
        current = self.tab_widget.currentWidget()
        kept: tuple[Any, str] | None = None
        if selected is None and current is not None and current.property('kind') is not None:
            kept = (
                current.property('kind'),
                self.tab_widget.tabText(self.tab_widget.currentIndex()),
            )
        self.tab_widget.blockSignals(True)
        while self.tab_widget.count() > self._fixed_count + 1:
            self.tab_widget.removeTab(self._fixed_count)
        replaced = [
            *(panel.widget for panel in self.body_panels),
            *(panel.widget for panel in self.ring_panels),
            *(panel.widget for panel in self.star_panels),
        ]
        for old_page in replaced:
            old_page.deleteLater()
        pages = [*self._build_body_tabs(), *self._build_ring_tabs(), *self._build_star_tabs()]
        index = 0
        for offset, (page, title) in enumerate(pages):
            tab_idx = self.tab_widget.insertTab(self._fixed_count + offset, page, title)
            kind = page.property('kind')
            if (kind, page.property('data_index')) == selected or (kind, title) == kept:
                index = tab_idx
        self.tab_widget.blockSignals(False)
        self._select_tab(index)
        self._validate_ranges()

    def _build_body_tabs(self) -> list[tuple[QWidget, str]]:
        """Build each body's panel, and return its page and title, nearest body first."""
        bodies = self._scene_list('bodies')
        self.body_panels = [self._build_body_panel(i) for i in range(len(bodies))]
        return [(self.body_panels[i].widget, _body_title(bodies, i)) for i in self._body_order()]

    def _body_order(self) -> list[int]:
        """The indices of the bodies, nearest first, then by name.

        A body whose range is unset follows every body with a range.
        """
        bodies = self._scene_list('bodies')
        ranges = self._body_ranges_km()
        return sorted(
            range(len(bodies)),
            key=lambda i: (
                math.isnan(ranges[i]),
                0.0 if math.isnan(ranges[i]) else ranges[i],
                _body_title(bodies, i).lower(),
            ),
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
        bar = self.tab_widget.tabBar()
        found = [self.tab_index(kind, data_index) for data_index in order]
        tab_indices = [tab_idx for tab_idx in found if tab_idx is not None]
        if bar is None or not tab_indices:
            return
        first = min(tab_indices)
        for offset, data_index in enumerate(order):
            current = self.tab_index(kind, data_index)
            if current is not None and current != first + offset:
                bar.moveTab(current, first + offset)

    def _build_ring_tabs(self) -> list[tuple[QWidget, str]]:
        """Build the panels of the ring features and the ring system, and return the pages.

        The ring system's page sits on the first feature's tab, so the features keep the
        order of the scene's list.
        """
        features = scene_ring_features(self._scene())
        self.ring_panels = [self._build_ring_panel(i) for i in range(len(features))]
        self.ring_system_panel = None
        if self.ring_panels:
            self.ring_system_panel = RingSystemPanel(
                scene=self._scene, on_edit=self._on_ring_system_panel_edited
            )
            self.ring_system_panel.load(self._scene())
            self.ring_panels[0].pages.addTab(scrolled(self.ring_system_panel.widget), 'Ring system')
        return [
            (panel.widget, _ring_title(features, i)) for i, panel in enumerate(self.ring_panels)
        ]

    def _build_star_tabs(self) -> list[tuple[QWidget, str]]:
        """Build each star's panel, and return its page and title, by name."""
        stars = self._scene_list('stars')
        self.star_panels = [self._build_star_panel(i) for i in range(len(stars))]
        return [(self.star_panels[i].widget, _star_title(stars, i)) for i in self._star_order()]

    def _body_ranges_km(self) -> list[float]:
        """The range at which the renderer draws each body (see :func:`body_ranges_km`)."""
        return body_ranges_km(self._scene())

    def _find_unique_range(self) -> float:
        """The smallest whole range, from a million km up, that differs from each body's and the
        ring system's."""
        taken = set(self._body_ranges_km())
        ring_system = self._scene().get('ring_system')
        if isinstance(ring_system, dict) and ring_system.get('range_km') is not None:
            taken.add(float(ring_system['range_km']))
        candidate = 1.0e6
        while candidate in taken:
            candidate += 1.0
        return candidate

    def refresh_ranges(self) -> None:
        """Put the body tabs in the order of the bodies' ranges and recheck the warning.

        The ranges follow the frame's plate scale, so an edit of any panel can change them.
        The tabs move without being rebuilt, so the control being edited keeps its focus.
        """
        self._reorder_kind_tabs('body', self._body_order())
        self._validate_ranges()

    def _finish_object_edit(self) -> None:
        """Refresh the body ranges, then redraw, after any object panel wrote the scene.

        Whether the scene validates decides the body ranges, so every object edit refreshes
        the tab order and the duplicate-range warning, not only an edit of a body.
        """
        self.refresh_ranges()
        self._request_update()

    def _validate_ranges(self) -> None:
        """Show a warning above the tabs while two bodies share a range.

        A body whose range is unresolved, because validation refuses the scene, is left out.
        """
        ranges = [value for value in self._body_ranges_km() if not math.isnan(value)]
        duplicates = len(ranges) != len(set(ranges))
        self.warning_label.setText('Warning: duplicate body ranges' if duplicates else '')

    def _build_body_panel(self, idx: int) -> BodyPanel:
        """Build and load the panel of the body at ``idx``, tagged for the tab lookups."""
        panel = BodyPanel(
            idx,
            scene=self._scene,
            on_edit=self._on_body_panel_edited,
            on_delete=lambda edited: self.delete_object('body', edited.index),
            on_message=self._show_message,
        )
        panel.load(self._scene())
        panel.widget.setProperty('kind', 'body')
        panel.widget.setProperty('data_index', idx)
        return panel

    def _on_body_panel_edited(self, panel: BodyPanel) -> None:
        """Write an edited body into the scene, retitle its tab, and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        names_before = ring_planet_choices(self._scene())
        panel.save(self._scene())
        self._follow_planets(names_before, None)
        self.reload_object('ring', 0)
        tab_idx = self.tab_index('body', panel.index)
        if tab_idx is not None:
            self.tab_widget.setTabText(
                tab_idx, _body_title(self._scene_list('bodies'), panel.index)
            )
        self._finish_object_edit()

    def _build_ring_panel(self, idx: int) -> RingFeaturePanel:
        """Build and load the panel of the ring feature at ``idx``, tagged for the tab
        lookups."""
        panel = RingFeaturePanel(
            idx,
            scene=self._scene,
            on_edit=self._on_ring_panel_edited,
            on_delete=lambda edited: self.delete_object('ring', edited.index),
            on_message=self._show_message,
        )
        panel.load(self._scene())
        panel.widget.setProperty('kind', 'ring')
        panel.widget.setProperty('data_index', idx)
        return panel

    def _on_ring_panel_edited(self, panel: RingFeaturePanel) -> None:
        """Write an edited ring feature into the scene, retitle its tab, and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        panel.save(self._scene())
        tab_idx = self.tab_index('ring', panel.index)
        if tab_idx is not None:
            features = scene_ring_features(self._scene())
            self.tab_widget.setTabText(tab_idx, _ring_title(features, panel.index))
        self._finish_object_edit()

    def _on_ring_system_panel_edited(self, panel: BlockPanel) -> None:
        """Write the edited ring system's keys into the scene and redraw.

        Parameters:
            panel: The ring system's panel.
        """
        panel.save(self._scene())
        self._finish_object_edit()

    def _build_star_panel(self, idx: int) -> StarPanel:
        """Build and load the panel of the star at ``idx``, tagged for the tab lookups."""
        panel = StarPanel(
            idx,
            scene=self._scene,
            on_edit=self._on_star_panel_edited,
            on_delete=lambda edited: self.delete_object('star', edited.index),
        )
        panel.load(self._scene())
        panel.widget.setProperty('kind', 'star')
        panel.widget.setProperty('data_index', idx)
        return panel

    def _on_star_panel_edited(self, panel: StarPanel) -> None:
        """Write an edited star into the scene, retitle its tab, and redraw.

        Parameters:
            panel: The panel whose controls the operator edited.
        """
        panel.save(self._scene())
        tab_idx = self.tab_index('star', panel.index)
        if tab_idx is not None:
            self.tab_widget.setTabText(tab_idx, _star_title(self._scene_list('stars'), panel.index))
        self._reorder_kind_tabs('star', self._star_order())
        self._finish_object_edit()
