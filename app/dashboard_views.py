"""Pictures of the dashboard as PNG files in memory: the room and the films.

The 3D picture is the offscreen render of the room; the dose picture is drawn
with the film panel of the project's dose figure. Film coordinates in mm.
"""

from io import BytesIO

from matplotlib.figure import Figure
from PIL import Image

from radotester.room import Room
from radotester.simulation import FilmDoses, Simulator
from radotester.viz.dose_figure import (
    COLOUR_BAR_LABEL,
    FilmView,
    colour_bar_extend,
    draw_dose_panel,
    film_view,
)
from radotester.viz.render import RgbImage, render_node
from radotester.viz.scene_config import SceneConfig
from radotester.viz.style import new_figure, project_style

# Widest picture the page shows as it is, px: Streamlit scales down and
# encodes again any wider image at every run of the script.
WIDEST_PICTURE_PX = 1460

# The dose picture: two films, each planned and delivered, laid out by hand,
# because solving a layout at every slider move takes longer than drawing.
# The size is in px; the rest are fractions of the width and of the height:
# the left edge of each column of panels, the bottom edge of each row, the
# side of a panel, and the left, bottom, width and height of the colour bar.
# Source: layout choices made for the dashboard, where the picture takes
# about half of a wide page; drawn at the resolution of the project's figures.
DOSE_FIGURE_SIZE_PX = (1200, 1200)
PANEL_LEFT = (0.115, 0.625)
PANEL_BOTTOM = (0.63, 0.19)
PANEL_SIDE = 0.32
COLOUR_BAR_BOX = (0.25, 0.085, 0.5, 0.022)

# Compression effort of both pictures, 0 (none) to 9: a low effort keeps a
# slider move quick. Source: this project's choice.
PNG_EFFORT = 1

PLANNED_HEADING = "Planned"
DELIVERED_HEADING = "Delivered"


def png_bytes(image: RgbImage) -> bytes:
    """Return an RGB image of shape (height, width, 3) as the bytes of a PNG."""
    buffer = BytesIO()
    Image.fromarray(image).save(buffer, format="PNG", compress_level=PNG_EFFORT)
    return buffer.getvalue()


def picture_config(config: SceneConfig) -> SceneConfig:
    """Return ``config`` with its image no wider than the page shows as it is.

    A wider image is made ``WIDEST_PICTURE_PX`` wide, in px, at its own
    aspect; everything else is kept.
    """
    image = config.image
    width_px = min(image.width_px, WIDEST_PICTURE_PX)
    height_px = round(image.height_px * width_px / image.width_px)
    size = {"width_px": width_px, "height_px": height_px}
    return config.model_copy(update={"image": image.model_copy(update=size)})


def scene_png(room: Room, node: int) -> bytes:
    """Return the picture of ``room`` with the arm aiming the beam of ``node``.

    The beam of that node is the highlighted one. The picture is a PNG with
    the look of the scene configuration, at the size of ``picture_config``.

    Raises
    ------
    ValueError
        If ``node`` is not a reachable node of the plan. Whatever the
        platform raises when it has no OpenGL context is passed on.
    """
    config = picture_config(room.scene_config)
    image = render_node(room.layout, room.nodes, room.plan, node, config)
    return png_bytes(image)


def film_views(simulator: Simulator, films: FilmDoses) -> list[FilmView]:
    """Return ``films``, doses on the analysis films, as the dose panels show them.

    Each dose is taken as a fraction of the planned maximum in the target.

    Raises
    ------
    ValueError
        If the dose on a film lies so far off that its centre cannot be read.
    """
    dose = simulator.dose
    return [
        film_view(film, on_film, simulator.planned_max, dose.metric.isodose_level)
        for film, on_film in zip(dose.films, films, strict=True)
    ]


def dose_comparison(
    simulator: Simulator, delivered: FilmDoses, tick_step_mm: float
) -> Figure:
    """Return the figure of the planned dose beside the delivered dose.

    One row per analysis film, of which there are two, the plan on the left
    and ``delivered``, the dose of one delivery on those films, on the right,
    all on one colour scale; the axes are ticked every ``tick_step_mm``.

    Raises
    ------
    ValueError
        If the delivered dose lies so far off that its centre cannot be read.
    """
    columns = {
        PLANNED_HEADING: film_views(simulator, simulator.planned_films),
        DELIVERED_HEADING: film_views(simulator, delivered),
    }
    ball_radius_mm = simulator.dose.ball.radius_mm
    with project_style():
        figure = new_figure(DOSE_FIGURE_SIZE_PX)
        figure.set_layout_engine("none")
        for left, (heading, views) in zip(PANEL_LEFT, columns.items(), strict=True):
            for bottom, view in zip(PANEL_BOTTOM, views, strict=True):
                axes = figure.add_axes((left, bottom, PANEL_SIDE, PANEL_SIDE))
                image = draw_dose_panel(axes, view, ball_radius_mm, tick_step_mm)
                axes.set_title(f"{heading}: {view.film.name} film")
        every_view = [view for views in columns.values() for view in views]
        figure.colorbar(
            image,
            cax=figure.add_axes(COLOUR_BAR_BOX),
            orientation="horizontal",
            label=COLOUR_BAR_LABEL,
            extend=colour_bar_extend(every_view),
        )
    return figure


def figure_png(figure: Figure) -> bytes:
    """Return ``figure`` as the bytes of a PNG, at its own size and resolution."""
    buffer = BytesIO()
    with project_style():
        figure.savefig(
            buffer,
            format="png",
            metadata={"Software": None},
            pil_kwargs={"compress_level": PNG_EFFORT},
        )
    return buffer.getvalue()
