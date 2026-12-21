"""
Simple plotting class for each pynapple object.
Create a unique canvas/renderer for each class
"""

import os
import sys
import threading
import warnings
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pygfx as gfx
import pynapple as nap

# from line_profiler import profile
from matplotlib.colors import Colormap
from matplotlib.pyplot import colormaps

from .controller import (
    GetController,
    SpanController,
    SpanXLockController,
    SpanXYLockController,
    SpanYLockController,
)
from .display_modes import ImageMode, LinesMode, MultiXvsYMode, XvsYMode
from .interval_set import IntervalSetInterface
from .plot_manager import _PlotManager
from .synchronization_rules import (
    _match_pan_on_x_axis,
    _match_set_xlim,
    _match_zoom_on_x_axis,
)
from .threads.metadata_to_color_maps import MetadataMappingThread
from .utils import (
    GRADED_COLOR_LIST,
    get_plot_attribute,
    get_plot_min_max,
    map_screen_to_world,
    trim_kwargs,
)


def _is_headless():
    """Check if running in a headless environment across all platforms."""
    # Always headless in CI
    if os.environ.get("CI"):
        return True

    # Linux: check DISPLAY
    if sys.platform.startswith("linux"):
        return not os.environ.get("DISPLAY")

    # macOS and Windows: assume we have a display unless explicitly set to offscreen
    return os.environ.get("QT_QPA_PLATFORM") == "offscreen"


if _is_headless():
    from rendercanvas.offscreen import loop
else:
    from rendercanvas.auto import loop


dict_sync_funcs = {
    "pan": _match_pan_on_x_axis,
    "zoom": _match_zoom_on_x_axis,
    "zoom_to_point": _match_zoom_on_x_axis,
    "set_xlim": _match_set_xlim,
}

spike_sdf = """
// Normalize coordinates relative to size
let uv = coord / size;
// Distance to vertical center line (x = 0)
let line_thickness = 0.2;
let dist = abs(uv.x) - line_thickness;
return dist * size;
"""


class _BasePlot(IntervalSetInterface):
    """
    Base class for time-aligned visualizations using pygfx.

    This class sets up the rendering infrastructure, including a canvas, scene,
    camera, rulers, and rendering thread. It is intended to be subclassed by specific
    plot implementations that display time series or intervals data.

    Parameters
    ----------
    data : Ts, Tsd, TsdFrame, IntervalSet or TsGroup object
        The dataset to be visualized. Must be pynapple object.
    parent : Optional[Any], default=None
        Optional parent widget for integration in GUI applications.
    maintain_aspect : bool, default=False
        If True, maintains the aspect ratio in the orthographic camera.

    Attributes
    ----------
    _data : Ts, Tsd, TsdFrame, IntervalSet or TsGroup object
        Pynapple object
    canvas : RendererCanvas
        The rendering canvas using the WGPU backend.
    color_mapping_thread : MetadataMappingThread
        A separate thread for mapping metadata to visual colors.
    renderer : gfx.WgpuRenderer
        The WGPU renderer responsible for drawing the scene.
    scene : gfx.Scene
        The scene graph containing all graphical objects.
    ruler_x : gfx.Ruler
        Horizontal axis ruler with ticks shown on the right.
    ruler_y : gfx.Ruler
        Vertical axis ruler with ticks on the left and minimum spacing.
    ruler_ref_time : gfx.Line
        A vertical line indicating a reference time point (e.g., center).
    camera : gfx.OrthographicCamera
        Orthographic camera with optional aspect ratio locking.
    _cmap : str
        Default colormap name used for visual mapping (e.g., "viridis").
    """

    def __init__(self, data, parent=None, maintain_aspect=False, background="black"):
        super().__init__()

        # Store the input data for later use
        self._data = data

        # Create a GPU-accelerated canvas for rendering, optionally with a parent widget
        if parent:  # Assuming it's a Qt background
            from rendercanvas.qt import RenderCanvas

            self.canvas = RenderCanvas(parent=parent)
        else:
            if _is_headless():
                from rendercanvas.offscreen import RenderCanvas
            else:
                from rendercanvas.auto import RenderCanvas
            self.canvas = RenderCanvas()

        # Create a WGPU-based renderer attached to the canvas
        self.renderer = gfx.WgpuRenderer(
            self.canvas
        )  ## 97% time of super.__init__(...) when running `large_nwb_main.py`

        # Create a new scene to hold and manage objects
        self.scene = gfx.Scene()

        # Store and optionally render the background color
        self._background = background
        self.scene.add(gfx.Background.from_color(background))

        # Add a horizontal ruler (x-axis) with ticks above
        self.ruler_x = gfx.Ruler(tick_side="left")

        # Add a vertical ruler (y-axis) with ticks on the left and minimum spacing
        self.ruler_y = gfx.Ruler(tick_side="right")

        # A vertical reference line, for the center time point
        self.ruler_ref_time = gfx.Line(
            gfx.Geometry(positions=[[0, 0, 0], [0, 0, 0]]),  # Placeholder geometry
            gfx.LineMaterial(thickness=0.5, color="#B4F8C8"),  # Thin light green line
        )

        # Render rulers on top of graphics (lines/images)
        for ruler in (self.ruler_x, self.ruler_y, self.ruler_ref_time):
            ruler.render_order = 1
            for child in ruler.children:
                child.render_order = 1

        # Crosshair lines: shown on right-click, anchored to world coordinates
        self._crosshair_v = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), dtype="float32")),
            gfx.LineMaterial(thickness=1.0, color="#FFD700"),
        )
        self._crosshair_h = gfx.Line(
            gfx.Geometry(positions=np.zeros((2, 3), dtype="float32")),
            gfx.LineMaterial(thickness=1.0, color="#FFD700"),
        )
        for _ch in (self._crosshair_v, self._crosshair_h):
            _ch.visible = False
            _ch.render_order = 2
        self._crosshair_pos = None  # (world_x, world_y) anchor, or None
        self._crosshair_label_callback = None  # set by Qt widget layer
        self.scene.add(self._crosshair_v, self._crosshair_h)

        # Use an orthographic camera to preserve scale without perspective distortion
        self.camera = gfx.OrthographicCamera(maintain_aspect=maintain_aspect)

        # Initialize a separate thread to handle metadata-to-color mapping
        self.color_mapping_thread = MetadataMappingThread(data)

        # Set default colormap for rendering
        self._cmap = "viridis"

        # Set the plot manager that store past actions only for data with metadata class
        if isinstance(data, (nap.TsGroup, nap.IntervalSet)):
            index = data.index
        elif isinstance(data, nap.TsdFrame):
            index = data.columns
        else:
            index = []
        self._manager = _PlotManager(index=index, base_plot=self)

        # Axis lock state — toggled by "y" and "x" keys
        self._y_locked = False
        self._x_locked = False
        self._active_controller_key = None  # set by subclasses that use _controllers

        # Register epoch-jump handler for all plot types (no-op until epochs are added)
        self.renderer.add_event_handler(self._jump_epoch, "key_down")
        self.renderer.add_event_handler(self._dismiss_crosshair, "key_down")
        self.renderer.add_event_handler(self._on_pointer_down, "double_click")

    def get_plot_state(self) -> dict:
        """Return plot-type-specific display state for serialization.

        Subclasses override this to capture whatever is needed to restore
        the current visual appearance — e.g. display mode and scale for
        ``PlotTsdFrame``, or marker sizes for ``PlotTsGroup``.  The base
        implementation returns ``None`` (no plot-specific state).

        Returns
        -------
        dict or None
        """

    def set_plot_state(self, state, available_vars: dict | None):
        """Restore plot-type-specific display state produced by :meth:`get_plot_state`.

        Parameters
        ----------
        state : dict or None
            Value previously returned by :meth:`get_plot_state`.
        available_vars: dict
            The available nap variables.
        """

    def get_state(self) -> dict:
        """Return the full serializable state of this plot.

        Aggregates three layers:

        - ``"manager"``: sort_by / group_by / color_by actions.
        - ``"interval_sets"``: overlay color and alpha keyed by label.
        - ``"plot"``: plot-type-specific state (mode, scale, clim, …).

        Returns
        -------
        dict
        """
        state = {}
        state["view"] = self.controller.get_view()
        if self._manager is not None:
            state["manager"] = self._manager.get_state()
        state["interval_sets"] = self._interval_state
        state["plot"] = self.get_plot_state()
        state["active_controller"] = self._active_controller_key
        return state

    def from_state(self, state: dict, available_vars: dict):
        """Restore the full plot state from a previously saved dict.

        Guards against missing keys so that layouts saved by older
        versions of pynaviz can still be loaded without error.

        Parameters
        ----------
        state : dict
            Dictionary produced by :meth:`get_state`.
        available_vars : dict
            Mapping of ``variable name → nap variable`` used to
            look up overlays by name.
        """
        if "manager" in state:
            # a replayed color_by is skipped or deferred while the color maps are computed
            self.color_mapping_thread.wait_until_done()
            index = self._manager.index
            self._manager = self._manager.from_state(self, state=state["manager"], index=index)
        if "interval_sets" in state:
            available_isets = {
                k: v for k, v in available_vars.items() if isinstance(v, nap.IntervalSet)
            }
            self._interval_set_from_state(state["interval_sets"], available_isets=available_isets)
        if "plot" in state:
            self.set_plot_state(state["plot"], available_vars=available_vars)
        if "active_controller" in state and state["active_controller"] is not None:
            self._switch_controller(self._active_controller_key, state["active_controller"])

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, data):
        self.color_mapping_thread.update_maps(data)
        self._data = data

    @property
    def cmap(self):
        return self._cmap

    @cmap.setter
    def cmap(self, value):
        if isinstance(value, Colormap) and hasattr(value, "name"):
            self._cmap = value.name
        elif not isinstance(value, str):
            warnings.warn(
                message=f"Invalid colormap {value}. 'cmap' must be a matplotlib 'Colormap'.",
                category=UserWarning,
                stacklevel=2,
            )
            return
        if value not in plt.colormaps():
            warnings.warn(
                message=f"Invalid colormap {value}. 'cmap' must be a matplotlib 'Colormap'.",
                category=UserWarning,
                stacklevel=2,
            )
            return
        self._cmap = value

    def _default_line_color(self):
        """Return a line color that contrasts with the background.

        Returns "black" for light backgrounds and "white" for dark or unset backgrounds.
        """
        if self._background == "black":
            return "white"
        c = gfx.Color(self._background)
        luminance = 0.299 * c.r + 0.587 * c.g + 0.114 * c.b
        return "black" if luminance > 0.5 else "white"

    def animate(self):
        """
        Updates the positions of rulers and reference lines based on the current
        world coordinate bounds and triggers a re-render of the scene.

        This method performs the following:
        - Computes the visible world coordinate bounds.
        - Updates the horizontal (x) and vertical (y) rulers accordingly.
        - Repositions the center time reference line in the scene.
        - Re-renders the scene using the current camera and canvas settings.

        Notes
        -----
        This method should be called whenever the visible region of the plot
        changes (e.g., after zooming, panning, or resizing the canvas).
        """
        world_xmin, world_xmax, world_ymin, world_ymax = get_plot_min_max(self)

        # X axis
        self.ruler_x.start_pos = world_xmin, 0, -10
        self.ruler_x.end_pos = world_xmax, 0, -10
        self.ruler_x.start_value = self.ruler_x.start_pos[0]
        self.ruler_x.update(self.camera, self.canvas.get_logical_size())

        # Y axis
        self.ruler_y.start_pos = world_xmin, world_ymin, -10
        self.ruler_y.end_pos = world_xmin, world_ymax, -10
        self.ruler_y.start_value = self.ruler_y.start_pos[1]
        self.ruler_y.update(self.camera, self.canvas.get_logical_size())

        # Center time Ref axis
        self.ruler_ref_time.geometry.positions.data[:, 0] = (
            world_xmin + (world_xmax - world_xmin) / 2
        )
        self.ruler_ref_time.geometry.positions.data[:, 1] = np.array(
            [world_ymin - 10, world_ymax + 10]
        )
        self.ruler_ref_time.geometry.positions.update_full()

        if self._crosshair_pos is not None:
            self._update_crosshair()

        self.renderer.render(self.scene, self.camera)

    # ------------------------------------------------------------------
    # Crosshair (right-click)
    # ------------------------------------------------------------------

    def _on_pointer_down(self, event):
        if self._crosshair_pos is not None:
            # Second right-click: hide crosshair
            self._crosshair_pos = None
            self._crosshair_v.visible = False
            self._crosshair_h.visible = False
            if self._crosshair_label_callback:
                self._crosshair_label_callback(None, None, None)
            return
        world = map_screen_to_world(self.camera, (event.x, event.y), self.renderer.logical_size)
        self._crosshair_pos = (float(world[0]), float(world[1]))
        self._update_crosshair()

    def _dismiss_crosshair(self, event):
        if event.type != "key_down" or event.key != "Escape":
            return
        if self._crosshair_pos is None:
            return
        self._crosshair_pos = None
        self._crosshair_v.visible = False
        self._crosshair_h.visible = False
        if self._crosshair_label_callback:
            self._crosshair_label_callback(None, None, None)

    def _update_crosshair(self):
        x, y = self._crosshair_pos
        xmin, xmax, ymin, ymax = get_plot_min_max(self)
        self._crosshair_v.geometry.positions.data[:] = [[x, ymin - 10, 0], [x, ymax + 10, 0]]
        self._crosshair_v.geometry.positions.update_full()
        self._crosshair_v.visible = True
        self._crosshair_h.geometry.positions.data[:] = [[xmin - 10, y, 0], [xmax + 10, y, 0]]
        self._crosshair_h.geometry.positions.update_full()
        self._crosshair_h.visible = True
        if self._crosshair_label_callback:
            self._crosshair_label_callback(x, y, self._get_crosshair_label(x, y))

    def _get_crosshair_label(self, x, y):
        return f"t = {x:.4f} s\ny = {y:.4f}"

    # ------------------------------------------------------------------

    def show(self):
        """To show the canvas in case of GLFW context used"""
        loop.run()

    def color_by(
        self,
        metadata_name: str,
        cmap_name: str = "viridis",
        vmin: float = 0.0,
        vmax: float = 100.0,
    ) -> None:
        """
        Applies color mapping to plot elements based on a metadata field.

        This method retrieves values from the given metadata field and maps them
        to colors using the specified colormap and value range. The mapped colors
        are applied to each plot element's material. If color mappings are still
        being computed in a background thread, the function retries after a short delay.

        Parameters
        ----------
        metadata_name : str
            Name of the metadata field used for color mapping.
        cmap_name : str, default="viridis"
            Name of the colormap to apply (e.g., "jet", "plasma", "viridis").
        vmin : float, default=0.0
            Minimum value for the colormap normalization.
        vmax : float, default=100.0
            Maximum value for the colormap normalization.

        Notes
        -----
        - If the `color_mapping_thread` is still running, the method defers execution
          by 25 milliseconds and retries automatically.
        - If no appropriate color map is found for the metadata, a warning is issued.
        - Requires `self.data` to support `get_info()` for metadata retrieval.
        - Triggers a canvas redraw by calling `self.animate()` after updating colors.

        Warnings
        --------
        UserWarning
            Raised when the specified metadata field has no associated color mapping.
        """
        # If the color mapping thread is still processing, retry in 25 milliseconds
        if self.color_mapping_thread.is_running():
            slot = lambda: self.color_by(metadata_name, cmap_name=cmap_name, vmin=vmin, vmax=vmax)
            threading.Timer(0.025, slot).start()
            return

        # Set the current colormap
        self.cmap = cmap_name

        # Get the metadata-to-color mapping function for the given metadata field
        map_to_colors = self.color_mapping_thread.color_maps.get(metadata_name, None)

        # Warn the user if the color map is missing
        if map_to_colors is None:
            warnings.warn(
                message=f"Cannot find appropriate color mapping for {metadata_name} metadata.",
                category=UserWarning,
                stacklevel=2,
            )
        else:
            # Prepare keyword arguments for the color mapping function
            map_kwargs = trim_kwargs(
                map_to_colors, {"cmap": colormaps[self.cmap], "vmin": vmin, "vmax": vmax}
            )

            # Get the material objects that will have their colors updated
            materials = get_plot_attribute(self, "material")

            # Get the metadata values for each plotted element
            values = self.data.get_info(metadata_name) if hasattr(self.data, "get_info") else {}

            # If metadata is found and mapping works, update the material colors
            if len(values):
                map_color = map_to_colors(values, **map_kwargs)
                if map_color is not None:
                    for c in materials:
                        materials[c].color = map_color[values[c]]

                    # Request a redraw of the canvas to reflect the new colors
                    self.canvas.request_draw(self.animate)
            self._manager.color_by(
                values, metadata_name=metadata_name, cmap_name=cmap_name, vmin=vmin, vmax=vmax
            )

    def sort_by(self, metadata_name: str, mode: str | None = "ascending"):
        pass

    def group_by(self, metadata_name: str):
        pass

    def _switch_controller(self, from_key, to_key):
        """Disable *from_key* controller, enable *to_key*, and transfer the ID."""
        old = self._controllers[from_key]
        new = self._controllers[to_key]
        old.enabled = False
        cid = old._controller_id
        new.enabled = True
        if new._controller_id is None:
            new.controller_id = cid
        self.controller = new
        self._active_controller_key = to_key
        self.controller._send_switch_event()

    def _get_span_lock_key(self):
        """Return the controller key matching the current y/x lock state."""
        # In image mode Y is always locked by the display; only x-lock varies.
        if self._active_controller_key in ("span_image", "span_image_xlock"):
            return "span_image_xlock" if self._x_locked else "span_image"
        # Lines mode: full 4-way matrix
        if self._y_locked and self._x_locked:
            return "span_xylock"
        elif self._y_locked:
            return "span_ylock"
        elif self._x_locked:
            return "span_xlock"
        return "span"

    def _toggle_y_lock(self, event):
        """Toggle y-axis lock on 'y' keypress."""
        if event.type != "key_down" or event.key != "y":
            return
        if self._active_controller_key not in ("span", "span_ylock", "span_xlock", "span_xylock"):
            return
        self._y_locked = not self._y_locked
        self._switch_controller(self._active_controller_key, self._get_span_lock_key())

    def _toggle_x_lock(self, event):
        """Toggle x-axis lock on 'x' keypress."""
        if event.type != "key_down" or event.key != "x":
            return
        if self._active_controller_key not in (
            "span",
            "span_ylock",
            "span_xlock",
            "span_xylock",
            "span_image",
            "span_image_xlock",
        ):
            return
        self._x_locked = not self._x_locked
        self._switch_controller(self._active_controller_key, self._get_span_lock_key())

    def _page_pan(self, event):
        """Pan left/right by one full x-axis width on ArrowLeft/ArrowRight (no modifier)."""
        if event.type != "key_down":
            return
        if event.key not in ("ArrowLeft", "ArrowRight"):
            return
        if "Control" in event.modifiers:
            return  # Ctrl+Arrow is reserved for jump-to-interval
        if not isinstance(self.controller, SpanController):
            return
        xmin, xmax = self.controller.get_xlim()
        width = xmax - xmin
        if event.key == "ArrowRight":
            self.controller.set_xlim(xmin + width, xmax + width)
        else:
            self.controller.set_xlim(xmin - width, xmax - width)

    def jump_to_next_epoch(self) -> None:
        """Jump to the start of the next superposed epoch (across all added interval sets)."""
        if not self._epochs:
            return
        all_starts = np.sort(np.concatenate([ep.start for ep in self._epochs.values()]))
        current_t = self._get_jump_reference_time()
        if current_t is None:
            return
        index = np.searchsorted(all_starts, current_t, side="right")
        index = np.clip(index, 0, len(all_starts) - 1)
        new_t = all_starts[index]
        if new_t > current_t:
            self._jump_to_time(new_t)

    def jump_to_previous_epoch(self) -> None:
        """Jump to the start of the previous superposed epoch (across all added interval sets)."""
        if not self._epochs:
            return
        all_starts = np.sort(np.concatenate([ep.start for ep in self._epochs.values()]))
        current_t = self._get_jump_reference_time()
        if current_t is None:
            return
        index = np.searchsorted(all_starts, current_t, side="left") - 1
        index = np.clip(index, 0, len(all_starts) - 1)
        new_t = all_starts[index]
        if new_t < current_t:
            self._jump_to_time(new_t)

    def _get_jump_reference_time(self) -> float | None:
        """Return the current time used for epoch jumps.

        In X-vs-Y mode the camera x-axis is a spatial coordinate, so the
        playhead time of the GetController is used instead.
        """
        if isinstance(self.controller, GetController):
            if self.controller._current_time is not None:
                return float(self.controller._current_time)
            if self.controller.data is None or not len(self.controller.data):
                return None
            return self.controller._get_frame_time()
        return float(self.controller._get_camera_state()["position"][0])

    def _jump_to_time(self, target_time: float) -> None:
        """Move the view (or the X-vs-Y playhead) to a time."""
        if isinstance(self.controller, GetController):
            # GetController has no go_to; move the playhead instead.
            self.controller.set_frame(float(target_time))
        else:
            self.controller.go_to(target_time)

    def _jump_epoch(self, event):
        """Jump to next/previous superposed epoch on Ctrl+Arrow (when epochs are present)."""
        if event.type != "key_down" or "Control" not in event.modifiers:
            return
        if not self._epochs:
            return
        if event.key == "ArrowRight":
            self.jump_to_next_epoch()
        elif event.key == "ArrowLeft":
            self.jump_to_previous_epoch()

    def close(self):
        if hasattr(self, "color_mapping_thread"):
            self.color_mapping_thread.shutdown()
        if hasattr(self, "canvas"):
            if self.canvas is not None:
                self.canvas.close()
            self.canvas = None
        for attr in ["renderer", "scene", "camera", "ruler_x", "ruler_y", "ruler_ref_time"]:
            if hasattr(self, attr):
                setattr(self, attr, None)

    @staticmethod
    def _initialize_offset(index: list) -> np.ndarray:
        return np.zeros(len(index))


class PlotTsd(_BasePlot):
    """
    Visualization for 1-dimensional pynapple time series object (``nap.Tsd``)

    This class renders a continuous 1D time series as a line plot and manages
    user interaction through a `SpanController`. It supports optional synchronization
    across multiple plots and rendering via WebGPU.

    Parameters
    ----------
    data : nap.Tsd
        The time series data to be visualized (timestamps + values).
    index : Optional[int], default=None
        Controller index used for synchronized interaction (e.g., panning across multiple plots).
    parent : Optional[Any], default=None
        Optional parent widget (e.g., in a Qt context).

    Attributes
    ----------
    controller : SpanController
        Manages viewport updates, syncing, and linked plot interactions.
    line : gfx.Line
        The main line plot showing the time series.
    """

    def __init__(
        self,
        data: nap.Tsd,
        index: int | None = None,
        parent: Any | None = None,
        background: str | None = "black",
    ) -> None:
        super().__init__(data=data, parent=parent, background=background)

        # Create controllers for span-based interaction (with optional axis locks)
        _ctrl_kwargs = {
            "camera": self.camera,
            "renderer": self.renderer,
            "dict_sync_funcs": dict_sync_funcs,
            "plot_callbacks": [],
        }
        self._controllers = {
            "span": SpanController(controller_id=index, **_ctrl_kwargs),
            "span_ylock": SpanYLockController(enabled=False, **_ctrl_kwargs),
            "span_xlock": SpanXLockController(enabled=False, **_ctrl_kwargs),
            "span_xylock": SpanXYLockController(enabled=False, **_ctrl_kwargs),
        }
        self._active_controller_key = "span"
        self.controller = self._controllers["span"]

        # Prepare geometry: stack time, data, and zeros (Z=0) into (N, 3) float32 positions
        positions = np.stack((data.t, data.d, np.zeros_like(data.d))).T
        positions = positions.astype("float32")

        # Create a line geometry and material to render the time series
        self.line = gfx.Line(
            gfx.Geometry(positions=positions),
            gfx.LineMaterial(thickness=4.0, color="#aaf"),  # light blue line
        )

        # Add rulers and line to the scene
        self.scene.add(self.ruler_x, self.ruler_y, self.ruler_ref_time, self.line)

        # Register key handlers for axis lock toggles and panning
        self.renderer.add_event_handler(self._toggle_y_lock, "key_down")
        self.renderer.add_event_handler(self._toggle_x_lock, "key_down")
        self.renderer.add_event_handler(self._page_pan, "key_down")

        # By default showing only the first second.
        # Weirdly rulers don't show if show_rect is not called
        # in the init
        # self.camera.show_rect(0, 1, data.min(), data.max())
        minmax = np.array([np.nanmin(data.d), np.nanmax(data.d)])
        if np.any(np.isnan(minmax)):
            minmax = np.array([0, 1])
        self.controller.set_view(0, 1, float(minmax[0]), float(minmax[1]))

        # Request an initial draw of the scene
        self.canvas.request_draw(self.animate)


class PlotTsdFrame(_BasePlot):
    """Visualization of a multi-column pynapple time series (``nap.TsdFrame``).

    Supports three display modes toggled at runtime:

    - **lines** (default): each column rendered as a line with vertex colors.
    - **image**: all columns as a heatmap texture.
    - **x_vs_y**: one column plotted against another with a time marker.

    Parameters
    ----------
    data : nap.TsdFrame
        The column-based time series data.
    index : int, optional
        Controller ID for synchronizing with other plots.
    parent : optional
        GUI parent widget (e.g. QWidget).
    window_size : float, optional
        Streaming window duration in seconds. If None, computed to fit
        up to 256 MB of memory.
    display_mode : str, default "lines"
        Initial display mode ("lines" or "image"). Toggle with the "m" key.
    background : str or tuple, optional
        Background color (e.g. ``"white"``, ``"black"``, ``"#272822"``).
    """

    def __init__(
        self,
        data: nap.TsdFrame,
        index: int | None = None,
        parent: Any | None = None,
        window_size: float | None = None,
        display_mode: str = "lines",
        background: str | None = "black",
    ):
        super().__init__(data=data, parent=parent, background=background)
        self._data = data

        if display_mode not in ("lines", "image"):
            raise ValueError(f"display_mode must be 'lines' or 'image', got '{display_mode}'")
        self._display_mode = display_mode

        default_color = self._default_line_color()
        self._modes = {
            "lines": LinesMode(data, self._manager, window_size, default_color=default_color),
            "image": ImageMode(data, self._manager),
            "x_vs_y": XvsYMode(data, self._manager, default_color=default_color),
        }
        self._mode = self._modes[display_mode]
        self._mode.initialize_graphic()

        self.scene.add(self.ruler_x, self.ruler_y, self.ruler_ref_time, self._mode.graphic)

        self.renderer.add_event_handler(self._rescale, "key_down")
        self.renderer.add_event_handler(self._reset, "key_down")
        self.renderer.add_event_handler(self._toggle_display_mode, "key_down")
        self.renderer.add_event_handler(self._toggle_y_lock, "key_down")
        self.renderer.add_event_handler(self._toggle_x_lock, "key_down")
        self.renderer.add_event_handler(self._page_pan, "key_down")

        _span_kwargs = {
            "camera": self.camera,
            "renderer": self.renderer,
            "dict_sync_funcs": dict_sync_funcs,
        }
        _lines_cbs = self._modes["lines"].get_callbacks()
        self._controllers = {
            "span": SpanController(
                controller_id=index,
                plot_callbacks=_lines_cbs,
                **_span_kwargs,
            ),
            # y-lock toggled by the user in lines mode — uses lines callbacks
            "span_ylock": SpanYLockController(
                plot_callbacks=_lines_cbs,
                enabled=False,
                **_span_kwargs,
            ),
            # image mode controller — uses image callbacks, key separate from span_ylock
            "span_image": SpanYLockController(
                plot_callbacks=self._modes["image"].get_callbacks(),
                enabled=False,
                **_span_kwargs,
            ),
            # image mode + x-axis locked
            "span_image_xlock": SpanXYLockController(
                plot_callbacks=self._modes["image"].get_callbacks(),
                enabled=False,
                **_span_kwargs,
            ),
            "span_xlock": SpanXLockController(
                plot_callbacks=_lines_cbs,
                enabled=False,
                **_span_kwargs,
            ),
            "span_xylock": SpanXYLockController(
                plot_callbacks=_lines_cbs,
                enabled=False,
                **_span_kwargs,
            ),
            "get": GetController(
                camera=self.camera,
                renderer=self.renderer,
                data=None,
                buffer=None,
                plot_callbacks=self._modes["x_vs_y"].get_callbacks(),
                enabled=False,
            ),
        }

        initial_key = self._mode.controller_key
        for key, ctrl in self._controllers.items():
            if key == initial_key:
                ctrl.enabled = True
                if ctrl._controller_id is None:
                    ctrl.controller_id = index
                self.controller = ctrl
            else:
                ctrl.enabled = False
        self._active_controller_key = initial_key

        self._flush(start=0, end=1)

        minmax = self._get_min_max()
        self.controller.set_view(
            xmin=0,
            xmax=1,
            ymin=float(np.nanmin(minmax[:, 0])),
            ymax=float(np.nanmax(minmax[:, 1])),
        )
        self.canvas.request_draw(self.animate)

    @property
    def graphic(self):
        """The active pygfx graphic, delegated to the current display mode."""
        return self._mode.graphic

    @property
    def x_vs_y_columns(self) -> list:
        """Return columns available for X-vs-Y."""
        return list(self.data.columns)

    @property
    def supports_x_vs_y(self) -> bool:
        """Whether X-vs-Y is available."""
        return len(self.x_vs_y_columns) >= 2

    @property
    def supports_assigned_x_vs_y_colors(self) -> bool:
        """Whether X-vs-Y can retain per-entry colors."""
        return False

    def _flush(self, start, end):
        """Compute a data slice from (start, end) and flush the active mode."""
        slice_ = self._mode.stream.get_slice(start, end)
        self._mode.flush(slice_)

    def _get_min_max(self):
        """Return per-column [min, max] array of shape (n_columns, 2).

        Uses the raw data when available in memory, otherwise falls back
        to the current mode's buffer.
        """
        if isinstance(self.data.values, np.ndarray) and not isinstance(
            self.data.values, np.memmap
        ):
            return np.stack([np.nanmin(self.data, 0), np.nanmax(self.data, 0)]).T

        minmax = self._mode.get_buffer_min_max()
        if np.any(np.isnan(minmax)):
            try:
                return np.array([np.nanmin(self.data[0:100], 0), np.nanmax(self.data[0:100], 0)]).T
            except Exception:
                return np.array([[0, 1]] * self.data.shape[1])
        return minmax

    def _rescale(self, event):
        """Handle 'i'/'d' keys to rescale amplitudes (lines) or clim (image)."""
        if event.type == "key_down" and event.key in ("i", "d"):
            self._mode.rescale(event.key)
            self.canvas.request_draw(self.animate)

    def _set_mode(self, mode: str, state=None) -> None:
        """Switch display mode and optionally restore mode-specific state.

        This is the single entry point for all mode transitions (lines →
        image, lines → x_vs_y, etc.) as well as for applying saved state
        to the current mode without switching.  It is called by
        ``_reset``, ``_toggle_display_mode``, ``plot_x_vs_y``, and
        ``set_plot_state``.

        Parameters
        ----------
        mode : str
            Target display mode: ``"lines"``, ``"image"``, or ``"x_vs_y"``.
        state : dict or None
            Mode-specific state returned by the mode's ``get_state()``.
            When ``None`` and the mode is unchanged this is a no-op.
        """
        switching = self._display_mode != mode
        if not switching and state is None:
            return

        if switching:
            old_key = self._active_controller_key
            self.scene.remove(self._mode.graphic)
            if self._display_mode == "x_vs_y":
                self.scene.remove(self._mode.time_point)
                self.scene.add(self.ruler_ref_time)
            self._y_locked = False
            self._x_locked = False
            self._display_mode = mode
            self._mode = self._modes[mode]
            if old_key != self._mode.controller_key:
                self._switch_controller(old_key, self._mode.controller_key)

        if mode == "x_vs_y":
            if switching:
                self._mode._request_draw = lambda: self.canvas.request_draw(self.animate)
            if state is not None:
                self._mode.update_parameters(
                    x_col=state["x_col"],
                    y_col=state["y_col"],
                    color=state.get(
                        "color",
                        self._default_line_color(),
                    ),
                    style=state.get("style", "lines"),
                    range_mode=state.get("range_mode", "full"),
                    window_before=state.get("window_before", 1.0),
                    window_after=state.get("window_after", 1.0),
                    thickness=state.get("thickness", 1.0),
                    markersize=state.get("markersize", 10.0),
                )

            if switching:
                self.scene.remove(self.ruler_ref_time)
            else:
                # Already in x_vs_y with new parameters: the style, color or
                # columns may have changed, so the graphic must be rebuilt.
                self.scene.remove(self._mode.graphic)
                self.scene.remove(self._mode.time_point)
            self._mode.initialize_graphic()
            self.scene.add(self._mode.graphic)
            self.scene.add(self._mode.time_point)
            current_time = self.ruler_ref_time.geometry.positions.data[0][0]
            self.controller.frame_index = self.data.get_slice(current_time).start
            self.controller._current_time = current_time
            self.controller.data = self.data.loc[[self._mode.x_col, self._mode.y_col]]
            self.controller.buffer = self._mode.time_point.geometry.positions
            self._mode._update_buffer(self.controller.frame_index)
            self.controller.set_view(
                np.nanmin(self._mode.buffer[:, 0]),
                np.nanmax(self._mode.buffer[:, 0]),
                np.nanmin(self._mode.buffer[:, 1]),
                np.nanmax(self._mode.buffer[:, 1]),
            )
            self.canvas.request_draw(self.animate)
            return

        # lines / image
        if switching:
            self._mode.initialize_graphic()
            self.scene.add(self._mode.graphic)

        if state is not None:
            self._mode.set_state(state)

        self._flush(*self.controller.get_xlim())
        minmax = self._get_min_max()
        if self._display_mode == "image":
            if state is None:
                self._mode.graphic.material.clim = (
                    float(np.nanmin(minmax[:, 0])),
                    float(np.nanmax(minmax[:, 1])),
                )
            self.controller.set_ylim(0, self.data.shape[1])
        else:  # lines
            if self._manager.is_sorted or self._manager.is_grouped:
                self.controller.set_ylim(0, float(np.max(self._manager.offset) + 1))
            else:
                self.controller.set_ylim(
                    float(np.nanmin(minmax[:, 0])), float(np.nanmax(minmax[:, 1]))
                )
        self.canvas.request_draw(self.animate)

    def _reset(self, event):
        """Handle 'r' key to reset the view. Transitions back to lines mode."""
        if event.type == "key_down" and event.key == "r":
            self._manager.reset(self)
            self._set_mode("lines")

    def _toggle_display_mode(self, event):
        """Toggle between 'lines' and 'image' on 'm' key."""
        if event.type == "key_down" and event.key == "m":
            if not isinstance(self.controller, SpanController):
                return
            new_mode = "image" if self._display_mode == "lines" else "lines"
            self._set_mode(new_mode)

    def _update(self, action_name):
        """Refresh the plot after a sort_by, group_by, or toggle_visibility action."""
        if action_name in ["sort_by", "group_by"]:
            if self._manager.is_sorted ^ self._manager.is_grouped:
                minmax = self._get_min_max()
                range_vals = np.diff(minmax, 1)
                # safety scaling for constant lines
                range_vals[range_vals == 0] = np.min(range_vals[range_vals != 0])
                self._manager.scale = 1 / range_vals

            self._manager.offset = self._manager.offset + 1 - self._manager.offset.min()
            self._manager.snapshot_base_offset()
            self._flush(*self.controller.get_xlim())
            self.controller.set_ylim(0, np.max(self._manager.offset) + 1)

        if action_name == "toggle_visibility":
            if self._manager.is_sorted or self._manager.is_grouped:
                y_max = self._manager.compact_visible_offsets()
                self.controller.set_ylim(0, y_max + 1)
            self._mode.update_visibility()

        self.canvas.request_draw(self.animate)

    def sort_by(self, metadata_name: str, mode: str | None = "ascending") -> None:
        """Sort channels vertically by a metadata field.

        Parameters
        ----------
        metadata_name : str
            Metadata key to sort by.
        mode : str, optional
            "ascending" (default) or "descending".
        """
        values = dict(self.data.get_info(metadata_name)) if hasattr(self.data, "get_info") else {}
        if len(values):
            self._manager.sort_by(values, metadata_name=metadata_name, mode=mode)
            self._update("sort_by")

    def group_by(self, metadata_name: str, **kwargs):
        """Group channels vertically by a metadata field.

        Parameters
        ----------
        metadata_name : str
            Metadata key to group by.
        """
        values = dict(self.data.get_info(metadata_name)) if hasattr(self.data, "get_info") else {}
        if len(values):
            self._manager.group_by(values, metadata_name=metadata_name, **kwargs)
            self._update("group_by")

    def color_by(
        self,
        metadata_name: str,
        cmap_name: str = "viridis",
        vmin: float = 0.0,
        vmax: float = 100.0,
    ) -> None:
        """Apply color mapping to channels based on a metadata field.

        Parameters
        ----------
        metadata_name : str
            Metadata field used for color mapping.
        cmap_name : str, default "viridis"
            Matplotlib colormap name.
        vmin : float, default 0.0
            Minimum value for colormap normalization.
        vmax : float, default 100.0
            Maximum value for colormap normalization.
        """
        if not self.color_mapping_thread.colormap_ready.is_set():
            slot = lambda: self.color_by(metadata_name, cmap_name=cmap_name, vmin=vmin, vmax=vmax)
            threading.Timer(0.025, slot).start()
            return

        self.cmap = cmap_name
        map_to_colors = self.color_mapping_thread.color_maps.get(metadata_name, None)

        if map_to_colors is None:
            warnings.warn(
                message=f"Cannot find appropriate color mapping for {metadata_name} metadata.",
                category=UserWarning,
                stacklevel=2,
            )
            return

        values = self.data.get_info(metadata_name) if hasattr(self.data, "get_info") else {}

        self._mode.color_by(cmap_name, metadata_name, vmin, vmax, map_to_colors, values)
        self.canvas.request_draw(self.animate)

    def plot_x_vs_y(
        self,
        x_col: str | float,
        y_col: str | float,
        color: str | tuple | None = None,
        style: str = "lines",
        range_mode: str = "full",
        window_before: float = 1.0,
        window_after: float = 1.0,
        thickness: float = 1.0,
        markersize: float = 10.0,
    ) -> None:
        """Plot one column against another."""
        if x_col not in self.data.columns:
            raise ValueError(f"Column {x_col!r} is not in data columns.")
        if y_col not in self.data.columns:
            raise ValueError(f"Column {y_col!r} is not in data columns.")
        # Validate before _set_mode tears down the current graphic.
        XvsYMode.validate_parameters(style, range_mode, window_before, window_after)

        if color is None:
            color = self._default_line_color()
        self._set_mode(
            "x_vs_y",
            state={
                "x_col": x_col,
                "y_col": y_col,
                "color": color,
                "style": style,
                "range_mode": range_mode,
                "window_before": float(window_before),
                "window_after": float(window_after),
                "thickness": float(thickness),
                "markersize": float(markersize),
            },
        )

    def _get_crosshair_label(self, x, y):
        if self._display_mode == "image":
            ch = int(np.clip(np.round(y), 0, self.data.shape[1] - 1))
            col = self.data.columns[ch]
            idx = int(np.clip(np.searchsorted(self.data.t, x), 0, len(self.data) - 1))
            val = self.data.values[idx, ch]
            return f"t = {x:.4f} s\nch = {col}\nval = {val:.4f}"
        return f"t = {x:.4f} s\ny = {y:.4f}"

    def get_plot_state(self) -> dict:
        """Return the current display mode and its serializable state.

        Returns
        -------
        dict
            ``{"mode": str, "mode_state": ...}`` where ``mode_state`` is
            whatever the active mode's ``get_state()`` returns.
        """
        return {
            "mode": self._display_mode,
            "mode_state": self._mode.get_state(),
        }

    def set_plot_state(self, state, available_vars=None) -> None:
        """Restore display mode and mode-specific state.

        Parameters
        ----------
        state : dict or None
            Value produced by :meth:`get_plot_state`.
        **available_vars:
            Unused, no extra argument needed.
        """
        if state is None:
            return
        self._set_mode(state["mode"], state["mode_state"])


class PlotTsGroup(_BasePlot):
    """Visualize a group of Ts, Tsd, or TsdFrame entries.

    Ts entries are drawn as a spike raster, Tsd and TsdFrame entries as lines.
    Groups mixing entry types, or holding other types, are drawn as a raster.
    """

    def __init__(
        self,
        data: nap.TsGroup,
        index: int | None = None,
        parent: Any | None = None,
        background: str | None = "black",
    ) -> None:
        super().__init__(
            data=data,
            parent=parent,
            background=background,
        )
        self._entry_kind = self._validate_entries()
        self._continuous = self._entry_kind in ("tsd", "tsd_frame")
        self._display_mode = "time"
        self._time_view = None
        self._xy_mode = MultiXvsYMode(data, self._manager)

        controller_kwargs = {
            "camera": self.camera,
            "renderer": self.renderer,
            "dict_sync_funcs": dict_sync_funcs,
        }
        self._controllers = {
            "span": SpanController(
                controller_id=index,
                **controller_kwargs,
            ),
            "span_ylock": SpanYLockController(
                enabled=False,
                **controller_kwargs,
            ),
            "span_xlock": SpanXLockController(
                enabled=False,
                **controller_kwargs,
            ),
            "span_xylock": SpanXYLockController(
                enabled=False,
                **controller_kwargs,
            ),
        }
        self._active_controller_key = "span"
        self.controller = self._controllers["span"]

        if self.supports_x_vs_y:
            # The playhead must cover every entry, not just the first one,
            # so build the controller's timeline from the union of all
            # entries' timestamps (it only reads `.t` from its data).
            timeline = nap.Ts(
                t=np.unique(np.concatenate([np.asarray(entry.t) for entry in self.data.values()]))
            )
            self._controllers["get"] = GetController(
                camera=self.camera,
                renderer=self.renderer,
                data=timeline,
                buffer=None,
                plot_callbacks=[self._update_x_vs_y],
                continuous_time=True,
                enabled=False,
            )

        self.graphic = {}
        self._entry_graphics = {}
        for entry_index, key in enumerate(data.keys()):
            graphics = self._create_entry_graphics(key, entry_index)
            self._entry_graphics[key] = graphics
            if len(graphics) == 1:
                self.graphic[key] = graphics[0]
            else:
                group = gfx.Group()
                group.add(*graphics)
                self.graphic[key] = group
        self._time_graphic = self.graphic
        self._time_entry_graphics = self._entry_graphics
        if not self._continuous:
            self._flush()

        self.scene.add(
            self.ruler_x,
            self.ruler_y,
            self.ruler_ref_time,
            *self.graphic.values(),
        )

        self.renderer.add_event_handler(self._rescale, "key_down")
        self.renderer.add_event_handler(self._reset, "key_down")
        self.renderer.add_event_handler(self._toggle_y_lock, "key_down")
        self.renderer.add_event_handler(self._toggle_x_lock, "key_down")
        self.renderer.add_event_handler(self._page_pan, "key_down")

        if self._continuous:
            ymin, ymax = self._get_continuous_ylim()
        else:
            ymin, ymax = self._get_raster_ylim()

        self.controller.set_view(0, 1, ymin, ymax)
        self.canvas.request_draw(self.animate)

    @property
    def supports_sorting(self) -> bool:
        """Whether entries can be vertically sorted."""
        return not self._continuous

    @property
    def supports_grouping(self) -> bool:
        """Whether entries can be vertically grouped."""
        return not self._continuous

    @property
    def x_vs_y_columns(self) -> list:
        """Return columns shared by every TsdFrame entry."""
        if self._entry_kind != "tsd_frame" or not len(self.data):
            return []

        keys = list(self.data.keys())
        first_columns = list(self.data[keys[0]].columns)
        shared = set(first_columns)

        for key in keys[1:]:
            shared.intersection_update(self.data[key].columns)

        return [column for column in first_columns if column in shared]

    @property
    def supports_x_vs_y(self) -> bool:
        """Whether multi-entry X-vs-Y is available."""
        return self._entry_kind == "tsd_frame" and len(self.x_vs_y_columns) >= 2

    @property
    def supports_assigned_x_vs_y_colors(self) -> bool:
        """Whether X-vs-Y can retain normal-view entry colors."""
        return self.supports_x_vs_y

    @staticmethod
    def _get_entry_kind(entry: Any) -> str | None:
        """Return the supported entry type, or None if unsupported."""
        if isinstance(entry, nap.TsdFrame):
            return "tsd_frame"
        if isinstance(entry, nap.Tsd):
            return "tsd"
        if isinstance(entry, nap.Ts):
            return "ts"

        return None

    @classmethod
    def _get_group_kind(cls, data: nap.TsGroup) -> tuple[str, bool]:
        """Return the plotting kind of the group and whether entries are homogeneous.

        Mixed or unsupported groups fall back to a spike raster of the timestamps.
        """
        kinds = {cls._get_entry_kind(data[key]) for key in data.keys()}
        if len(kinds) == 1 and None not in kinds:
            return kinds.pop(), True

        return "ts", not kinds

    def _validate_entries(self) -> str:
        """Return the plotting kind, warning when falling back to a raster."""
        kind, homogeneous = self._get_group_kind(self.data)
        if not homogeneous:
            warnings.warn(
                "TsGroup entries are not all Ts, all Tsd, or all TsdFrame. "
                "Plotting the timestamps as a spike raster.",
                UserWarning,
                stacklevel=3,
            )

        return kind

    def _create_entry_graphics(
        self,
        key: Any,
        entry_index: int,
    ) -> list:
        """Create all graphics belonging to one entry."""
        entry = self.data[key]
        color = GRADED_COLOR_LIST[entry_index % len(GRADED_COLOR_LIST)]

        if self._entry_kind == "ts":
            return [
                self._create_spike_graphic(
                    entry,
                    entry_index,
                    color,
                )
            ]

        return self._create_trace_graphics(entry, color)

    @staticmethod
    def _create_spike_graphic(
        entry: nap.Ts,
        entry_index: int,
        color: Any,
    ) -> gfx.Points:
        """Create a spike-raster graphic."""
        positions = np.column_stack(
            (
                entry.t,
                np.full(len(entry), entry_index),
                np.ones(len(entry)),
            )
        ).astype("float32")

        return gfx.Points(
            gfx.Geometry(positions=positions),
            gfx.PointsMarkerMaterial(
                size=10,
                color=color,
                opacity=1,
                marker="custom",
                custom_sdf=spike_sdf,
            ),
        )

    @staticmethod
    def _create_trace_graphics(
        entry: nap.Tsd | nap.TsdFrame,
        color: Any,
    ) -> list:
        """Create one line per continuous trace."""
        values = np.asarray(entry.d)
        if values.ndim == 1:
            values = values[:, np.newaxis]

        time = np.asarray(entry.t, dtype="float32")
        depth = np.zeros(len(entry), dtype="float32")
        graphics = []

        for column_index in range(values.shape[1]):
            positions = np.column_stack(
                (
                    time,
                    values[:, column_index],
                    depth,
                )
            ).astype("float32")

            graphics.append(
                gfx.Line(
                    gfx.Geometry(positions=positions),
                    gfx.LineMaterial(
                        thickness=1.0,
                        color=color,
                    ),
                )
            )

        return graphics

    def _get_raster_ylim(self) -> tuple[float, float]:
        """Return the y-axis range for spike entries."""
        if not len(self._manager.offset):
            return 0.0, 1.0

        return 0.0, float(np.max(self._manager.offset) + 1)

    def _get_continuous_ylim(self) -> tuple[float, float]:
        """Return the finite range across all continuous entries."""
        ymin = np.inf
        ymax = -np.inf

        for key in self.data:
            values = np.asarray(self.data[key].d)
            finite = values[np.isfinite(values)]

            if finite.size:
                ymin = min(ymin, float(np.min(finite)))
                ymax = max(ymax, float(np.max(finite)))

        if not np.isfinite(ymin) or not np.isfinite(ymax):
            return 0.0, 1.0

        if ymin == ymax:
            padding = max(abs(ymin) * 0.05, 0.5)
        else:
            padding = (ymax - ymin) * 0.05

        return ymin - padding, ymax + padding

    def _flush(self, slice_: slice | None = None) -> None:
        """Apply manager offsets to spike entries."""
        if self._continuous:
            return

        for key, graphics in self._entry_graphics.items():
            positions = graphics[0].geometry.positions
            positions.data[:, 1] = float(self._manager.data.loc[key]["offset"])
            positions.update_full()

    def _rescale(self, event: Any) -> None:
        """Resize spike markers or continuous lines."""
        if event.type != "key_down" or event.key not in ("i", "d"):
            return

        factor = 1.2 if event.key == "i" else 1 / 1.2

        for graphics in self._entry_graphics.values():
            for graphic in graphics:
                if isinstance(graphic, gfx.Line):
                    graphic.material.thickness = max(
                        0.1,
                        graphic.material.thickness * factor,
                    )
                else:
                    graphic.material.size = max(
                        1.0,
                        graphic.material.size * factor,
                    )

        # Keep the X-vs-Y state in sync so saved layouts and re-plots keep
        # the rescaled thickness / marker size.
        if self._display_mode == "x_vs_y":
            for graphic in self._xy_mode.graphics.values():
                if isinstance(graphic, gfx.Line):
                    self._xy_mode.thickness = float(graphic.material.thickness)
                else:
                    self._xy_mode.markersize = float(graphic.material.size)
                break

        self.canvas.request_draw(self.animate)

    def _reset(self, event: Any) -> None:
        """Reset ordering and the y-axis."""
        if event.type != "key_down" or event.key != "r":
            return

        if self._display_mode == "x_vs_y":
            self._set_time_mode()
            return

        self._manager.reset(self)

        if self._continuous:
            ymin, ymax = self._get_continuous_ylim()
        else:
            self._flush()
            ymin, ymax = self._get_raster_ylim()

        self.controller.set_ylim(ymin, ymax)
        self.canvas.request_draw(self.animate)

    def _update(
        self,
        action_name: str | None = None,
    ) -> None:
        """Update entry ordering or visibility."""
        if action_name in ("sort_by", "group_by"):
            if self._continuous:
                return

            self._flush()
            ymin, ymax = self._get_raster_ylim()
            self.controller.set_ylim(ymin, ymax)

        if action_name == "toggle_visibility":
            for key, graphic in self._time_graphic.items():
                visible = bool(self._manager.data.loc[key]["visible"])
                graphic.visible = visible

                if self._entry_kind == "ts":
                    graphic.material.opacity = float(visible)

            self._xy_mode.update_visibility()

        self.canvas.request_draw(self.animate)

    def sort_by(
        self,
        metadata_name: str,
        mode: str | None = "ascending",
    ) -> None:
        """Sort spike entries vertically by metadata."""
        if not self.supports_sorting:
            return

        values = dict(self.data.get_info(metadata_name)) if hasattr(self.data, "get_info") else {}
        if values:
            self._manager.sort_by(
                values,
                metadata_name=metadata_name,
                mode=mode,
            )
            self._update("sort_by")

    def group_by(
        self,
        metadata_name: str,
        **kwargs: Any,
    ) -> None:
        """Group spike entries vertically by metadata."""
        if not self.supports_grouping:
            return

        values = dict(self.data.get_info(metadata_name)) if hasattr(self.data, "get_info") else {}
        if values:
            self._manager.group_by(
                values,
                metadata_name=metadata_name,
                **kwargs,
            )
            self._update("group_by")

    def color_by(
        self,
        metadata_name: str,
        cmap_name: str = "viridis",
        vmin: float = 0.0,
        vmax: float = 100.0,
    ) -> None:
        """Color all graphics belonging to an entry by metadata."""
        if self.color_mapping_thread.is_running():
            slot = lambda: self.color_by(
                metadata_name,
                cmap_name=cmap_name,
                vmin=vmin,
                vmax=vmax,
            )
            threading.Timer(0.025, slot).start()
            return

        self.cmap = cmap_name
        map_to_colors = self.color_mapping_thread.color_maps.get(metadata_name)

        if map_to_colors is None:
            warnings.warn(
                f"Cannot find appropriate color mapping for {metadata_name} metadata.",
                UserWarning,
                stacklevel=2,
            )
            return

        values = self.data.get_info(metadata_name) if hasattr(self.data, "get_info") else {}
        if not len(values):
            return

        map_kwargs = trim_kwargs(
            map_to_colors,
            {
                "cmap": colormaps[self.cmap],
                "vmin": vmin,
                "vmax": vmax,
            },
        )
        mapped_colors = map_to_colors(values, **map_kwargs)

        if mapped_colors is not None:
            for key, graphics in self._time_entry_graphics.items():
                color = mapped_colors[values[key]]
                for graphic in graphics:
                    graphic.material.color = color

            if self._display_mode == "x_vs_y" and self._xy_mode.color_mode == "assigned":
                for key, graphic in self._xy_mode.graphics.items():
                    color = mapped_colors[values[key]]
                    rgba = gfx.Color(color)
                    # Only replace RGB: the alpha channel holds the
                    # per-vertex fade of the custom range mode.
                    graphic.geometry.colors.data[:, :3] = (
                        rgba.r,
                        rgba.g,
                        rgba.b,
                    )
                    graphic.geometry.colors.update_full()

            self.canvas.request_draw(self.animate)

        self._manager.color_by(
            values,
            metadata_name=metadata_name,
            cmap_name=cmap_name,
            vmin=vmin,
            vmax=vmax,
        )

    def get_plot_state(self) -> dict:
        """Return display state, sizes, and visibility."""
        size_attribute = "thickness" if self._continuous else "size"
        scale = {}

        for key, graphics in self._time_entry_graphics.items():
            sizes = [getattr(graphic.material, size_attribute) for graphic in graphics]
            scale[key] = sizes[0] if len(sizes) == 1 else sizes

        return {
            "mode": self._display_mode,
            "x_vs_y": (self._xy_mode.get_state() if self._display_mode == "x_vs_y" else None),
            "scale": scale,
            "visible": self._manager.visible.tolist(),
        }

    def set_plot_state(
        self,
        state: dict | None,
        available_vars: dict | None = None,
    ) -> None:
        """Restore graphic sizes and entry visibility."""
        if state is None:
            return

        size_attribute = "thickness" if self._continuous else "size"

        for saved_key, sizes in state.get("scale", {}).items():
            key = self._restore_graphic_key(saved_key)
            graphics = self._time_entry_graphics.get(key, [])

            if not isinstance(sizes, (list, tuple)):
                sizes = [sizes] * len(graphics)

            for graphic, size in zip(graphics, sizes, strict=False):
                setattr(graphic.material, size_attribute, size)

        if "visible" in state:
            self._manager.visible = state["visible"]
            self._update("toggle_visibility")

        x_vs_y_state = state.get("x_vs_y")
        if state.get("mode") == "x_vs_y" and x_vs_y_state is not None:
            self.plot_x_vs_y(**x_vs_y_state)

        self.canvas.request_draw(self.animate)

    def _restore_graphic_key(self, saved_key: Any) -> Any:
        """Recover a key converted during JSON serialization."""
        if saved_key in self._time_graphic:
            return saved_key

        for key in self._time_graphic:
            if str(key) == str(saved_key):
                return key

        return saved_key

    def _initialize_offset(self, index: list) -> np.ndarray:
        """Return raster offsets or zero continuous offsets."""
        kind, _ = self._get_group_kind(self.data)
        if kind == "ts":
            return np.arange(len(index), dtype="float32")

        return np.zeros(len(index), dtype="float32")

    def plot_x_vs_y(
        self,
        x_col: str | float,
        y_col: str | float,
        color: str | tuple | None = None,
        style: str = "lines",
        range_mode: str = "full",
        window_before: float = 1.0,
        window_after: float = 1.0,
        color_mode: str = "single",
        thickness: float = 1.0,
        markersize: float = 10.0,
    ) -> None:
        """Plot shared TsdFrame columns for every entry."""
        if not self.supports_x_vs_y:
            raise TypeError("X-vs-Y requires TsdFrame entries with at least two shared columns.")

        columns = self.x_vs_y_columns
        if x_col not in columns or y_col not in columns:
            raise ValueError(f"Columns {x_col!r} and {y_col!r} must exist in every entry.")
        # x_col == y_col is allowed (a diagonal), matching PlotTsdFrame.plot_x_vs_y.
        # Style, range, color-mode and window checks run in
        # MultiXvsYMode.update_parameters, before any graphic is touched.

        if color is None:
            color = self._default_line_color()

        state = {
            "x_col": x_col,
            "y_col": y_col,
            "color": color,
            "style": style,
            "range_mode": range_mode,
            "window_before": float(window_before),
            "window_after": float(window_after),
            "color_mode": color_mode,
            "thickness": float(thickness),
            "markersize": float(markersize),
        }

        assigned_colors = {
            key: graphics[0].material.color
            for key, graphics in self._time_entry_graphics.items()
            if graphics
        }

        self._xy_mode.update_parameters(**state)
        self._xy_mode.initialize_graphics(
            assigned_colors=assigned_colors,
        )
        self._set_x_vs_y_mode()

    def _set_x_vs_y_mode(self) -> None:
        """Activate multi-entry X-vs-Y mode."""
        if self._display_mode == "x_vs_y":
            current_time = self.controller._current_time
            self.scene.remove(*self.graphic.values())
        else:
            self._time_view = self.controller.get_view()
            current_time = float(self.ruler_ref_time.geometry.positions.data[0, 0])

            self.scene.remove(*self._time_graphic.values())
            self.scene.remove(self.ruler_ref_time)
            self._switch_controller(
                self._active_controller_key,
                "get",
            )

        self.graphic = self._xy_mode.graphics
        self._entry_graphics = self._xy_mode.entry_graphics
        self.scene.add(*self.graphic.values())
        self._display_mode = "x_vs_y"

        if current_time is None:
            current_time = float(self.controller.data.t[0])

        self.controller.set_frame(float(current_time))
        self._set_x_vs_y_view()
        self.canvas.request_draw(self.animate)

    def _set_time_mode(self) -> None:
        """Return to the normal time-series view."""
        if self._display_mode != "x_vs_y":
            return

        current_time = self.controller._current_time
        self.scene.remove(*self.graphic.values())

        self.graphic = self._time_graphic
        self._entry_graphics = self._time_entry_graphics
        self.scene.add(*self.graphic.values())
        self.scene.add(self.ruler_ref_time)

        # Restore the span controller matching the x/y lock flags, which are
        # left untouched while in X-vs-Y mode, so the lock state survives.
        self._switch_controller("get", self._get_span_lock_key())
        self._display_mode = "time"

        if self._time_view is not None:
            self.controller.set_view(*self._time_view)

        if current_time is not None:
            self.controller.go_to(float(current_time))

        self.canvas.request_draw(self.animate)

    def _update_x_vs_y(
        self,
        frame_index: int,
        event_type=None,
    ) -> None:
        """Update all X-vs-Y trajectories from the playhead time."""
        current_time = self.controller._current_time

        if current_time is None:
            reference = self.controller.data
            if reference is None or not len(reference):
                return

            frame_index = int(np.clip(frame_index, 0, len(reference) - 1))
            current_time = float(reference.t[frame_index])

        self._xy_mode.update_time(float(current_time))

    def _set_x_vs_y_view(self) -> None:
        """Fit the view to the full multi-entry X-vs-Y range."""
        xmin, xmax, ymin, ymax = self._xy_mode.get_bounds()
        xmin, xmax = self._pad_range(xmin, xmax)
        ymin, ymax = self._pad_range(ymin, ymax)
        self.controller.set_view(xmin, xmax, ymin, ymax)

    @staticmethod
    def _pad_range(
        minimum: float,
        maximum: float,
    ) -> tuple[float, float]:
        """Add padding to a numeric range."""
        if minimum == maximum:
            padding = max(abs(minimum) * 0.05, 0.5)
        else:
            padding = (maximum - minimum) * 0.05

        return minimum - padding, maximum + padding


class PlotTs(_BasePlot):
    """
    Visualization for pynapple timestamps object (``nap.Ts``) as vertical tick marks.

    Parameters
    ----------
    data : nap.Ts
        A Pynapple `Ts` object containing spike timestamps to visualize.
    index : Optional[int], default=None
        Controller index used for synchronized interaction (e.g., panning across multiple plots).
    parent : Optional[Any], default=None
        Optional parent widget (e.g., in a Qt context).

    """

    def __init__(self, data: nap.Ts, index=None, parent=None, background: str | None = "black"):
        # Initialize the base plot with provided data
        super().__init__(data=data, parent=parent, background=background)

        # Disable aspect ratio lock (x and y can scale independently)
        self.camera.maintain_aspect = False

        # Create the Pynaviz-specific controller to lock/synchronize vertical spans
        self.controller = SpanYLockController(
            camera=self.camera,
            renderer=self.renderer,
            controller_id=index,
            dict_sync_funcs=dict_sync_funcs,  # external sync registry
        )

        # Number of timestamps in the data
        n = len(data)

        # Build positions array for vertical tick marks:
        # For each timestamp, repeat the time 3 times (x coordinate)
        # and pair it with (0, 1, NaN) in y to form a vertical line segment
        # (NaN ensures gaps between line segments in pygfx)
        positions = np.stack(
            (
                np.repeat(data.t, 3),  # x: same timestamp repeated
                np.tile(np.array([0, 1, np.nan]), n),  # y: line from 0 to 1, then gap
                np.tile(np.array([1, 1, np.nan]), n),  # z: keep constant depth (1)
            )
        ).T
        positions = positions.astype("float32")

        # Create geometry and material for the tick marks
        geometry = gfx.Geometry(positions=positions)
        material = gfx.LineMaterial(thickness=2, color=(1, 0, 0, 1))  # solid red
        self.graphic = gfx.Line(geometry, material)

        # Add objects to the scene:
        # - x ruler (time axis)
        # - reference ruler (time marker)
        # - the spike train graphic
        self.scene.add(self.ruler_x, self.ruler_ref_time, self.graphic)

        # Connect key event handler for jumping to next/previous timestamp
        self.renderer.add_event_handler(self._jump, "key_down")
        self.renderer.add_event_handler(self._page_pan, "key_down")

        # Adjust camera to show full data range:
        self.controller.set_view(0, 1, -0.1, 1.0)

        # Request continuous redrawing with animation
        self.canvas.request_draw(self.animate)

    def _jump(self, event):
        """
        Handle key events for jumping to next/previous timestamp.

        Parameters
        ----------
        event : gfx.Event
            Key event containing type and pressed key.
        """
        if event.type == "key_down":
            ctrl = "Control" in event.modifiers
            # Ctrl+Arrow defers to _jump_epoch when superposed epochs are present
            if ctrl and self._epochs:
                return
            if (ctrl and event.key == "ArrowRight") or event.key == "n":
                self.jump_next()
            elif (ctrl and event.key == "ArrowLeft") or event.key == "p":
                self.jump_previous()

    def jump_next(self) -> None:
        """
        Jump to the next timestamp in the data.
        """
        current_t = self.controller._get_camera_state()["position"][0]
        index = np.searchsorted(self.data.index.values, current_t, side="right")
        index = np.clip(index, 0, len(self.data) - 1)
        new_t = self.data.index.values[index]
        if new_t > current_t:
            self.controller.go_to(new_t)

    def jump_previous(self) -> None:
        """
        Jump to the previous timestamp in the data.
        """
        current_t = self.controller._get_camera_state()["position"][0]
        index = np.searchsorted(self.data.index.values, current_t, side="left") - 1
        index = np.clip(index, 0, len(self.data) - 1)
        new_t = self.data.index.values[index]
        if new_t < current_t:
            self.controller.go_to(new_t)


class PlotIntervalSet(_BasePlot):
    """
    A visualization of a set of non-overlapping epochs (``nap.IntervalSet``).

    This class allows dynamic rendering of each interval in a `nap.IntervalSet`, with interactive
    controls for span navigation. It supports coloring, grouping, and sorting of intervals based on metadata.

    Parameters
    ----------
    data : nap.IntervalSet
        The set of intervals to be visualized, with optional metadata.
    index : Optional[int], default=None
        Unique ID for synchronizing with external controllers.
    parent : Optional[Any], default=None
        Optional GUI parent (e.g. QWidget in Qt).

    Attributes
    ----------
    controller : SpanController
        Active interactive controller for zooming or selecting.
    graphic : dict[str, gfx.Mesh] or gfx.Mesh
        Dictionary of rectangle meshes for each interval.
    """

    def __init__(
        self, data: nap.IntervalSet, index=None, parent=None, background: str | None = "black"
    ):
        super().__init__(data=data, parent=parent, background=background)
        self.camera.maintain_aspect = False

        # Pynaviz specific controller
        self.controller = SpanYLockController(
            camera=self.camera,
            renderer=self.renderer,
            controller_id=index,
            dict_sync_funcs=dict_sync_funcs,
        )

        self.graphic = self._create_and_plot_rectangle(data, color="cyan", transparency=1)
        # set to default position
        self._update()
        self.scene.add(self.ruler_x, self.ruler_y, self.ruler_ref_time)

        # Connect specific event handler for IntervalSet
        self.renderer.add_event_handler(self._reset, "key_down")
        self.renderer.add_event_handler(self._jump, "key_down")
        self.renderer.add_event_handler(self._page_pan, "key_down")

        # By default, showing only the first second.
        self.controller.set_view(0, 1, -0.1, 1)

        self.canvas.request_draw(self.animate)

    def _create_and_plot_rectangle(self, epoch, color, transparency):
        """Create one mesh per interval for independent vertical positioning."""
        _, _, ymin, ymax = get_plot_min_max(self)
        color = gfx.Color(*gfx.Color(color).rgb, transparency)
        height = ymax - ymin
        mesh_dict = {}
        ruler = getattr(self, "ruler_x", None)
        depth = (ruler.start_pos[-1] - 1) if ruler is not None else -1001.0

        for i, ep in enumerate(epoch):
            width = ep.end[0] - ep.start[0]
            geom = gfx.plane_geometry(width, height)
            material = gfx.MeshBasicMaterial(color=color, pick_write=True)
            mesh = gfx.Mesh(geom, material)
            mesh.local.position = np.array(
                [ep.start[0] + width / 2, ymin + height / 2, depth], dtype=np.float32
            )
            mesh_dict[i] = mesh

        self.scene.add(*mesh_dict.values())
        self.canvas.request_draw(self.animate)
        return mesh_dict

    def _reset(self, event):
        """
        "r" key reset the plot manager to initial view
        """
        if event.type == "key_down" and event.key == "r":
            self._manager.reset(self)
            self._update()

    def _update(self, action_name: str | None = None):
        """
        Update function for sort_by and group_by
        """
        if action_name in ["sort_by", "group_by"] or action_name is None:
            # Update the scale only if one action has been performed
            # Grabbing the material object
            geometries = get_plot_attribute(self, "geometry")  # Dict index -> geometry

            for c in geometries:
                geometries[c].positions.data[:2, 1] = self._manager.data.loc[c]["offset"].astype(
                    "float32"
                )
                geometries[c].positions.data[2:, 1] = (
                    self._manager.data.loc[c]["offset"].astype("float32") + 1
                )

                geometries[c].positions.update_full()

        if action_name in ["toggle_visibility"]:
            # No need to flush. Just change the colors buffer
            for c in self.graphic:
                if not self._manager.data.loc[c]["visible"]:
                    self.graphic[c].material.opacity = 0.0
                else:
                    self.graphic[c].material.opacity = 1.0

        # Update camera to fit the full y range
        ymax = np.max(self._manager.offset) + 1
        self.controller.set_ylim(-0.05 * ymax, ymax)

        # if action_name == "sort_by":
        if self._manager.y_ticks is not None:
            # shift y ticks by 0.5
            self.ruler_y.ticks = {k + 0.5: v for k, v in self._manager.y_ticks.items()}
        else:
            self.ruler_y.ticks = {0.5: ""}

        self.canvas.request_draw(self.animate)

    def get_plot_state(self) -> dict:
        """Return interval visibility as a JSON-serializable list.

        Returns
        -------
        dict
            ``{"visible": [bool, …]}`` ordered by manager index.
        """
        return {"visible": self._manager.visible.tolist()}

    def set_plot_state(self, state, available_vars=None):
        """Restore interval visibility.

        Parameters
        ----------
        state : dict
            Value produced by :meth:`get_plot_state`.
        available_vars : dict, optional
            Unused.
        """
        if "visible" in state:
            self._manager.visible = state["visible"]
            self._update("toggle_visibility")

    def sort_by(self, metadata_name: str, mode: str | None = "ascending") -> None:
        """
        Vertically sort the plotted intervals by a metadata field.

        Parameters
        ----------
        metadata_name : str
            Metadata key to sort by.
        """

        values = dict(self.data.get_info(metadata_name)) if hasattr(self.data, "get_info") else {}
        # If metadata found
        if len(values):
            # Sorting should happen depending on `groups` and `visible` attributes of _PlotManager
            self._manager.sort_by(values, mode=mode, metadata_name=metadata_name)
            self._update("sort_by")

    def group_by(self, metadata_name: str, **kwargs):
        """
        Group the intervals vertically by a metadata field.

        Parameters
        ----------
        metadata_name : str
            Metadata key to group by.
        """
        # Grabbing the metadata
        values = dict(self.data.get_info(metadata_name)) if hasattr(self.data, "get_info") else {}

        # If metadata found
        if len(values):
            # Grouping positions are computed depending on `order` and `visible` attributes of _PlotManager
            self._manager.group_by(values, metadata_name=metadata_name, **kwargs)
            self._update("group_by")

    def _jump(self, event):
        """
        Handle key events for jumping to next/previous interval.

        Parameters
        ----------
        event : gfx.Event
            Key event containing type and pressed key.
        """
        if event.type == "key_down":
            ctrl = "Control" in event.modifiers
            # Ctrl+Arrow defers to _jump_epoch when superposed epochs are present
            if ctrl and self._epochs:
                return
            if (ctrl and event.key == "ArrowRight") or event.key == "n":
                self.jump_next()
            elif (ctrl and event.key == "ArrowLeft") or event.key == "p":
                self.jump_previous()

    def jump_next(self) -> None:
        """
        Jump to the start of the next interval in the data.
        """
        current_t = self.controller._get_camera_state()["position"][0]
        index = np.searchsorted(self.data.start, current_t, side="right")
        index = np.clip(index, 0, len(self.data) - 1)
        new_t = self.data.start[index]
        if new_t > current_t:
            self.controller.go_to(new_t)

    def jump_previous(self) -> None:
        """
        Jump to the start of the previous interval in the data.
        """
        current_t = self.controller._get_camera_state()["position"][0]
        index = np.searchsorted(self.data.start, current_t, side="left") - 1
        index = np.clip(index, 0, len(self.data) - 1)
        new_t = self.data.start[index]
        if new_t < current_t:
            self.controller.go_to(new_t)
