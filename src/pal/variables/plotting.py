"""Plotly figures for the contents of a ProteusVariable."""

from __future__ import annotations

import itertools
import os
import typing as t
from numbers import Number

import plotly.graph_objects as go  # type: ignore
from plotly.subplots import make_subplots  # type: ignore

from .._maths import xp
from ..stochastic_scalar import StochasticScalar
from ._common import T


class _PlottingMixin(t.Generic[T]):
    """Plotly figures for the contents of a ProteusVariable.

    Attributes:
        dim_name: Name of the dimension the variable is indexed by.
        values: Variables held along that dimension.
    """

    dim_name: str
    values: dict[str, T]

    def histogram_plot(self, title: str | None = None) -> go.Figure:
        """Return overlaid Plotly histograms for the contained variables.

        Args:
            title: Optional title for the histogram.

        Returns:
            A Plotly figure.

        Notes:
            The underlying plotting validation raises TypeError for components that
            are neither numeric nor stochastic scalars.
        """
        items = self._stochastic_scalar_items()
        fig = go.Figure(layout=go.Layout(title=title))
        for label, value in items:
            # Passing the PAL object directly preserves Plotly's backend-neutral
            # array serialization, including GPU-backed stochastic scalars.
            fig.add_trace(go.Histogram(x=value, name=label))
        return fig

    def show_histogram(self, title: str | None = None) -> go.Figure:
        """Show and return histograms for the contained variables.

        This method is retained for backwards compatibility. New code can use
        :meth:`histogram_plot` and explicitly call ``.show()`` when required.

        Args:
            title: Optional title for the histogram.

        Returns:
            The Plotly figure that was displayed.
        """
        fig = self.histogram_plot(title=title)
        if os.getenv("PAL_SUPPRESS_PLOTS", "").lower() != "true":
            # Type ignore: plotly-stubs has incomplete type information
            fig.show()  # type: ignore[misc]
        return fig

    def box_plot(
        self,
        title: str | None = None,
        lower_percentile: float = 0.5,
        upper_percentile: float = 99.5,
    ) -> go.Figure:
        """Return overlaid Plotly box plots for the contained variables.

        The boxes show the first quartile, median, and third quartile. Whiskers
        show the configured lower and upper percentiles, and the mean is marked
        on each box. Raw simulation points and outliers are not displayed.

        Args:
            title: Optional title for the box plot.
            lower_percentile: Lower whisker percentile, from 0 to 100.
            upper_percentile: Upper whisker percentile, from 0 to 100.

        Returns:
            A Plotly figure.

        Raises:
            ValueError: If whisker percentiles are outside 0 to 100 or out of order.

        Notes:
            The underlying plotting validation raises TypeError for components that
            are neither numeric nor stochastic scalars.
        """
        if not 0 <= lower_percentile <= upper_percentile <= 100:
            raise ValueError("Whisker percentiles must satisfy 0 <= lower_percentile <= upper_percentile <= 100.")

        items = self._stochastic_scalar_items()
        fig = go.Figure(
            layout=go.Layout(
                title=title,
                xaxis=go.layout.XAxis(title=self.dim_name),
                yaxis=go.layout.YAxis(title="Value"),
            )
        )
        box_color = "#2F6B7C"
        for label, value in items:
            quartiles = t.cast(list[float], value.percentile([25, 50, 75]))
            fig.add_trace(
                go.Box(
                    x=[label],
                    q1=[quartiles[0]],
                    median=[quartiles[1]],
                    q3=[quartiles[2]],
                    lowerfence=[value.percentile(lower_percentile)],
                    upperfence=[value.percentile(upper_percentile)],
                    mean=[float(value.mean())],
                    boxpoints=False,
                    orientation="v",
                    marker={"color": box_color},
                    line={"color": box_color},
                    name=label,
                    showlegend=False,
                )
            )
        return fig

    def show_box_plot(
        self,
        title: str | None = None,
        lower_percentile: float = 0.5,
        upper_percentile: float = 99.5,
    ) -> go.Figure:
        """Show and return box plots for the contained variables.

        This method is retained for consistency with the other plotting helpers.
        New code can use :meth:`box_plot` and explicitly call ``.show()`` when required.

        Args:
            title: Optional title for the box plot.
            lower_percentile: Lower whisker percentile, from 0 to 100.
            upper_percentile: Upper whisker percentile, from 0 to 100.

        Returns:
            The Plotly figure that was displayed.
        """
        fig = self.box_plot(
            title=title,
            lower_percentile=lower_percentile,
            upper_percentile=upper_percentile,
        )
        if os.getenv("PAL_SUPPRESS_PLOTS", "").lower() != "true":
            # Type ignore: plotly-stubs has incomplete type information
            fig.show()  # type: ignore[misc]
        return fig

    def percentile_fan_plot(
        self,
        title: str | None = None,
        percentiles: t.Sequence[float] = (
            0.1,
            0.5,
            1.0,
            2.5,
            5.0,
            10.0,
            25.0,
            50.0,
            75.0,
            90.0,
            95.0,
            97.5,
            98.0,
            99.0,
            99.5,
        ),
    ) -> go.Figure:
        """Return a percentile fan plot across the contained dimensions.

        The percentile sequence must be sorted, contain 50, and have a central
        percentile with an equal number of percentiles on either side. Shaded
        bands are drawn between each pair of adjacent percentile levels,
        followed by the median and mean lines.

        Args:
            title: Optional title for the plot.
            percentiles: Ordered percentile levels from 0 to 100. The default
                draws fourteen adjacent bands from 0.1-0.5 through 99-99.5.

        Returns:
            A Plotly figure.

        Raises:
            ValueError: If the percentiles are invalid for a fan plot.

        Notes:
            The underlying plotting validation raises TypeError for components that
            are neither numeric nor stochastic scalars.
        """
        percentile_values = tuple(percentiles)
        if (
            len(percentile_values) < 3
            or len(percentile_values) % 2 == 0
            or any(not 0 <= percentile <= 100 for percentile in percentile_values)
            or tuple(sorted(percentile_values)) != percentile_values
            or percentile_values[len(percentile_values) // 2] != 50
        ):
            raise ValueError(
                "percentiles must be sorted, contain 50 as the central percentile, "
                "and have an equal number of levels on either side."
            )

        items = self._stochastic_scalar_items()
        labels = [label for label, _ in items]
        fig = go.Figure(
            layout=go.Layout(
                title=title,
                xaxis=go.layout.XAxis(title=self.dim_name),
                yaxis=go.layout.YAxis(title="Value"),
            )
        )
        pair_count = len(percentile_values) - 1
        outer_color = (0, 188, 254)
        inner_color = (28, 45, 145)

        def band_color(index: int) -> str:
            """Construct the fill color for a percentile band.

            Args:
                index: Index or slice selecting entries.

            Returns:
                Hexadecimal fill color for the specified band.
            """
            band_center = index + 0.5
            center = pair_count / 2
            distance_from_center = abs(band_center - center)
            outer_distance = center - 0.5
            fraction = 1 - max(distance_from_center - 0.5, 0) / max(outer_distance - 0.5, 1)
            channels = [
                round(outer_channel + fraction * (inner_channel - outer_channel))
                for outer_channel, inner_channel in zip(outer_color, inner_color, strict=False)
            ]
            return "#" + "".join(f"{channel:02X}" for channel in channels)

        def transparent_band_color(color: str) -> str:
            """Construct a translucent fill color for a percentile band.

            Args:
                color: Plot color to use for the selected series or band.

            Returns:
                RGBA fill color with partial opacity.
            """
            return f"rgba({int(color[1:3], 16)}, {int(color[3:5], 16)}, {int(color[5:7], 16)}, 0.56)"

        for band_index in range(pair_count):
            lower_percentile = percentile_values[band_index]
            upper_percentile = percentile_values[band_index + 1]
            lower_values = [value.percentile(lower_percentile) for _, value in items]
            upper_values = [value.percentile(upper_percentile) for _, value in items]
            color = band_color(band_index)
            band_name = f"{lower_percentile:g}-{upper_percentile:g}th percentile"
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=lower_values,
                    mode="lines",
                    line={"color": color, "width": 0},
                    name=band_name,
                    legendgroup=band_name,
                    showlegend=False,
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=labels,
                    y=upper_values,
                    mode="lines",
                    line={"color": color, "width": 0},
                    fill="tonexty",
                    fillcolor=transparent_band_color(color),
                    name=band_name,
                    legendgroup=band_name,
                    legendgrouptitle={"text": "Percentile bands"} if band_index == 0 else None,
                )
            )

        median_values = [value.percentile(50.0) for _, value in items]
        mean_values = [float(value.mean()) for _, value in items]
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=median_values,
                mode="lines+markers",
                line={"color": "#163B4D", "width": 2},
                name="Median",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=labels,
                y=mean_values,
                mode="lines+markers",
                line={"color": "#E76F2F", "width": 2, "dash": "dash"},
                name="Mean",
            )
        )
        return fig

    def show_percentile_fan_plot(
        self,
        title: str | None = None,
        percentiles: t.Sequence[float] = (
            0.1,
            0.5,
            1.0,
            2.5,
            5.0,
            10.0,
            25.0,
            50.0,
            75.0,
            90.0,
            95.0,
            97.5,
            98.0,
            99.0,
            99.5,
        ),
    ) -> go.Figure:
        """Show and return a percentile fan plot for the contained variables.

        Args:
            title: Title of the plot.
            percentiles: Percentile levels to display in the fan plot.

        Returns:
            Displayed Plotly percentile fan figure.
        """
        fig = self.percentile_fan_plot(title=title, percentiles=percentiles)
        if os.getenv("PAL_SUPPRESS_PLOTS", "").lower() != "true":
            # Type ignore: plotly-stubs has incomplete type information
            fig.show()  # type: ignore[misc]
        return fig

    def cdf_plot(self, title: str | None = None) -> go.Figure:
        """Return empirical CDF plots for the contained variables.

        Args:
            title: Optional title for the CDF plot.

        Returns:
            A Plotly figure.

        Notes:
            The underlying plotting validation raises TypeError for components that
            are neither numeric nor stochastic scalars.
        """
        items = self._stochastic_scalar_items()
        fig = go.Figure(layout=go.Layout(title=title))
        for label, value in items:
            sorted_values = StochasticScalar(xp.sort(value.values))
            cumulative_probabilities = StochasticScalar(xp.arange(value.n_sims) / value.n_sims)
            fig.add_trace(
                go.Scatter(
                    x=sorted_values,
                    y=cumulative_probabilities,
                    name=label,
                )
            )
        # Type ignore: plotly-stubs has incomplete type information
        fig.update_xaxes(title_text="Value")  # type: ignore[misc]
        # Type ignore: plotly-stubs has incomplete type information
        fig.update_yaxes(title_text="Cumulative Probability")  # type: ignore[misc]
        return fig

    def show_cdf(self, title: str | None = None) -> go.Figure:
        """Show and return empirical CDFs for the contained variables.

        This method is retained for backwards compatibility. New code can use
        :meth:`cdf_plot` and explicitly call ``.show()`` when required.

        Args:
            title: Optional title for the CDF plot.

        Returns:
            The Plotly figure that was displayed.
        """
        fig = self.cdf_plot(title=title)
        if os.getenv("PAL_SUPPRESS_PLOTS", "").lower() != "true":
            # Type ignore: plotly-stubs has incomplete type information
            fig.show()  # type: ignore[misc]
        return fig

    def rank_scatter_plot(self, frames: bool = False, title: str | None = None) -> go.Figure:
        """Return pairwise scatter plots of simulation ranks.

        Each unordered pair of contained ``StochasticScalar`` variables is plotted.
        By default the pairs are shown together as a triangular subplot matrix. When
        ``frames=True``, one pair is shown at a time using Plotly frames with a slider.

        Args:
            frames: Show one variable pair per Plotly frame instead of subplots.
            title: Optional figure title.

        Returns:
            A Plotly figure.
        """
        return self._pair_scatter(use_ranks=True, frames=frames, title=title)

    def value_scatter_plot(self, frames: bool = False, title: str | None = None) -> go.Figure:
        """Return pairwise scatter plots of simulated values.

        Each unordered pair of contained ``StochasticScalar`` variables is plotted.
        By default the pairs are shown together as a triangular subplot matrix. When
        ``frames=True``, one pair is shown at a time using Plotly frames with a slider.

        Args:
            frames: Show one variable pair per Plotly frame instead of subplots.
            title: Optional figure title.

        Returns:
            A Plotly figure.
        """
        return self._pair_scatter(use_ranks=False, frames=frames, title=title)

    def _stochastic_scalar_items(self) -> list[tuple[str, StochasticScalar]]:
        """Return top-level stochastic values, treating numeric values as constants.

        Returns:
            List of component labels and stochastic scalars, converting numeric constants
            to scalars.

        Raises:
            TypeError: If a component is neither numeric nor a stochastic scalar.
        """
        items: list[tuple[str, StochasticScalar]] = []
        for label, value in self.values.items():
            if isinstance(value, StochasticScalar):
                items.append((label, value))
            elif isinstance(value, Number) and not isinstance(value, complex):
                numeric_value = t.cast(int | float, value)
                items.append((label, StochasticScalar([float(numeric_value)])))
            else:
                raise TypeError(
                    "Plotting requires a ProteusVariable containing numeric or StochasticScalar "
                    f"values; {label!r} contains {type(value).__name__}."
                )
        return items

    def _pair_scatter(self, use_ranks: bool, frames: bool, title: str | None) -> go.Figure:
        """Build a pairwise rank or value scatter figure.

        Args:
            use_ranks: Whether to plot or calculate using ranks rather than raw values.
            frames: Whether to use animated frames to select component pairs.
            title: Title of the plot.

        Returns:
            Plotly figure for the component pairs, with animation frames when requested.

        Raises:
            ValueError: If fewer than two variables are available.
        """
        items = self._stochastic_scalar_items()
        if len(items) < 2:
            raise ValueError("Pairwise scatter plots require at least two variables.")

        pairs = list(itertools.combinations(range(len(items)), 2))

        def axis_title(label: str) -> str:
            """Construct the axis title for the selected component.

            Args:
                label: Label used to identify a plotted or indexed item.

            Returns:
                Component label, prefixed with Rank when ranks are plotted.
            """
            return f"Rank - {label}" if use_ranks else label

        def scatter_trace(i: int, j: int) -> go.Scattergl:
            """Construct a scatter trace for the selected component pair.

            Args:
                i: Index of the first plotted component.
                j: Index of the second plotted component.

            Returns:
                WebGL scatter trace for the requested component pair.
            """
            label_x, value_x = items[i]
            label_y, value_y = items[j]
            x = value_x.ranks if use_ranks else value_x
            y = value_y.ranks if use_ranks else value_y
            return go.Scattergl(
                x=x,
                y=y,
                mode="markers",
                marker={"size": 4, "opacity": 0.5},
                name=f"{label_x} vs {label_y}",
                showlegend=False,
            )

        if frames:
            frame_objects: list[go.Frame] = []
            for i, j in pairs:
                label_x, _ = items[i]
                label_y, _ = items[j]
                pair_name = f"{label_x} vs {label_y}"
                frame_objects.append(
                    go.Frame(
                        name=pair_name,
                        data=[scatter_trace(i, j)],
                        layout=go.Layout(
                            xaxis={"title": axis_title(label_x)},
                            yaxis={"title": axis_title(label_y)},
                        ),
                    )
                )

            first_i, first_j = pairs[0]
            first_x, _ = items[first_i]
            first_y, _ = items[first_j]
            slider_steps = [
                {
                    "args": [
                        [frame.name],
                        {
                            "frame": {"duration": 0, "redraw": True},
                            "mode": "immediate",
                            "transition": {"duration": 0},
                        },
                    ],
                    "label": frame.name,
                    "method": "animate",
                }
                for frame in frame_objects
            ]
            return go.Figure(
                data=[scatter_trace(first_i, first_j)],
                frames=frame_objects,
                layout=go.Layout(
                    title=title,
                    xaxis={"title": axis_title(first_x)},
                    yaxis={"title": axis_title(first_y)},
                    sliders=[{"active": 0, "steps": slider_steps}],
                ),
            )

        grid_size = len(items) - 1
        subplot_titles = [""] * (grid_size * grid_size)
        for i, j in pairs:
            label_x, _ = items[i]
            label_y, _ = items[j]
            subplot_titles[i * grid_size + (j - 1)] = f"{label_x} vs {label_y}"

        fig = make_subplots(rows=grid_size, cols=grid_size, subplot_titles=subplot_titles)
        for i, j in pairs:
            label_x, _ = items[i]
            label_y, _ = items[j]
            row = i + 1
            col = j
            fig.add_trace(scatter_trace(i, j), row=row, col=col)
            # Type ignore: plotly-stubs has incomplete type information
            fig.update_xaxes(title_text=axis_title(label_x), row=row, col=col)  # type: ignore[misc]
            fig.update_yaxes(title_text=axis_title(label_y), row=row, col=col)  # type: ignore[misc]

        fig.update_layout(title=title, showlegend=False)
        return fig
