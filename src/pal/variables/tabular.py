"""Tabular import and export for ProteusVariable."""

from __future__ import annotations

import os
import typing as t

import pandas as pd

if t.TYPE_CHECKING:
    from .core import ProteusVariable


class _TabularMixin:
    """Tabular import and export for ProteusVariable."""

    def to_dataframe(
        self,
        layout: str = "auto",
        *,
        dimension_columns: t.Sequence[str] | None = None,
        simulation_column: str = "Simulation",
        event_column: str = "Event",
        values_column: str = "value",
    ) -> pd.DataFrame:
        """Export as wide, nested MultiIndex, or long-form tabular data.

        Auto selects MultiIndex for regular nested stochastic variables and
        long form for claim lists or other heterogeneous data.
        Use pal.serialization.save for object persistence and coupling.

        Args:
            layout: Table layout to use; auto selects an appropriate representation.
            dimension_columns: Columns defining the hierarchy of variable dimensions.
            simulation_column: Column identifying the simulation index.
            event_column: Column identifying individual events within a simulation.
            values_column: Column containing the variable values.

        Returns:
            DataFrame in the requested wide, MultiIndex or long-form layout.
        """
        from ..data_interchange import to_dataframe

        return to_dataframe(
            t.cast("ProteusVariable[t.Any]", self),
            layout=layout,
            dimension_columns=dimension_columns,
            simulation_column=simulation_column,
            event_column=event_column,
            values_column=values_column,
        )

    @classmethod
    def from_dataframe(
        cls,
        data: pd.DataFrame,
        dim_name: str | None = None,
        values_column: str = "value",
        simulation_column: str | None = "Simulation",
        *,
        dimension_columns: t.Sequence[str] | None = None,
        event_column: str = "Event",
        n_sims: int | None = None,
        couple: bool = True,
        singleton_constants: bool = False,
    ) -> ProteusVariable[t.Any]:
        """Read tables; couple leaves sharing the imported scenario IDs by default.

        Args:
            data: Input data used to construct the variable.
            dim_name: Name of the dimension used for the result.
            values_column: Column containing the variable values.
            simulation_column: Column identifying the simulation index.
            dimension_columns: Columns defining the hierarchy of variable dimensions.
            event_column: Column identifying individual events within a simulation.
            n_sims: Number of simulations on the scenario axis.
            couple: Whether to couple restored stochastic leaves.
            singleton_constants: Treat one-row stochastic groups in long data as constants,
                excluding them from scenario-ID matching and coupling. Other groups must share IDs.

        Returns:
            Variable constructed from the table, with scenario coupling when requested.
        """
        from ..data_interchange import from_dataframe

        return from_dataframe(
            data,
            dim_name,
            values_column,
            simulation_column,
            dimension_columns=dimension_columns,
            event_column=event_column,
            n_sims=n_sims,
            couple=couple,
            singleton_constants=singleton_constants,
        )

    def to_csv(
        self,
        file_name: str | os.PathLike[str] | t.IO[t.Any],
        layout: str = "auto",
        *,
        dimension_columns: t.Sequence[str] | None = None,
        simulation_column: str = "Simulation",
        event_column: str = "Event",
        values_column: str = "value",
        storage_options: t.Mapping[str, t.Any] | None = None,
    ) -> None:
        """Export ordinary CSV to a local path, cloud URI or file-like object.

        Args:
            file_name: File path or supported storage URL.
            layout: Table layout to use; auto selects an appropriate representation.
            dimension_columns: Columns defining the hierarchy of variable dimensions.
            simulation_column: Column identifying the simulation index.
            event_column: Column identifying individual events within a simulation.
            values_column: Column containing the variable values.
            storage_options: Options passed to the storage filesystem.
        """
        from ..storage import open_file

        frame = self.to_dataframe(
            layout=layout,
            dimension_columns=dimension_columns,
            simulation_column=simulation_column,
            event_column=event_column,
            values_column=values_column,
        )
        with open_file(file_name, "wb", storage_options=storage_options) as output:
            frame.to_csv(output, index=isinstance(frame.columns, pd.MultiIndex), encoding="utf-8")

    @classmethod
    def from_csv(
        cls,
        file_name: str | os.PathLike[str] | t.IO[t.Any],
        dim_name: str | None = None,
        values_column: str = "value",
        simulation_column: str | None = "Simulation",
        *,
        dimension_columns: t.Sequence[str] | None = None,
        event_column: str = "Event",
        n_sims: int | None = None,
        header_rows: int | None = None,
        storage_options: t.Mapping[str, t.Any] | None = None,
        couple: bool = True,
        singleton_constants: bool = False,
    ) -> ProteusVariable[t.Any]:
        """Import CSV from any filesystem, including PAL's MultiIndex headers.

        header_rows overrides automatic detection for external pandas CSV.
        Existing positional arguments for one-dimensional imports are retained.

        Args:
            file_name: File path or supported storage URL.
            dim_name: Name of the dimension used for the result.
            values_column: Column containing the variable values.
            simulation_column: Column identifying the simulation index.
            dimension_columns: Columns defining the hierarchy of variable dimensions.
            event_column: Column identifying individual events within a simulation.
            n_sims: Number of simulations on the scenario axis.
            header_rows: Number of header rows describing the variable dimensions.
            storage_options: Options passed to the storage filesystem.
            couple: Whether to couple restored stochastic leaves.
            singleton_constants: Treat one-row stochastic groups in long data as constants,
                excluding them from scenario-ID matching and coupling. Other groups must share IDs.

        Returns:
            Variable constructed from the CSV records.

        Raises:
            ValueError: If a MultiIndex CSV is detected with fewer than two header rows.
        """
        import csv

        from ..storage import open_file

        with open_file(file_name, "rb", storage_options=storage_options) as input_file:
            if header_rows is None and simulation_column is not None:
                # Read only the first few records; do not load large claim lists
                # or download remote files merely to identify header rows.
                reader = csv.reader(
                    line.decode("utf-8-sig") if isinstance(line, bytes) else line for line in input_file
                )
                rows = [row for _, row in zip(range(33), reader, strict=False)]
                for i in range(2, len(rows)):
                    row = rows[i]
                    if (
                        row
                        and row[0] == simulation_column
                        and all(not cell for cell in row[1:])
                        and all(rows[k] and rows[k][0] for k in range(i))
                    ):
                        header_rows = i
                        break
                input_file.seek(0)
            if header_rows is not None:
                if header_rows < 2:
                    raise ValueError("MultiIndex CSV requires at least two header rows")
                frame: pd.DataFrame = pd.read_csv(input_file, header=list(range(header_rows)), index_col=0)
            else:
                frame = pd.read_csv(input_file)
        return cls.from_dataframe(
            frame,
            dim_name,
            values_column,
            simulation_column,
            dimension_columns=dimension_columns,
            event_column=event_column,
            n_sims=n_sims,
            couple=couple,
            singleton_constants=singleton_constants,
        )

    def to_parquet(
        self,
        file_name: str | os.PathLike[str] | t.IO[t.Any],
        layout: str = "auto",
        *,
        dimension_columns: t.Sequence[str] | None = None,
        simulation_column: str = "Simulation",
        event_column: str = "Event",
        values_column: str = "value",
        storage_options: t.Mapping[str, t.Any] | None = None,
    ) -> None:
        """Export ordinary Parquet to a local path, cloud URI or binary stream.

        Args:
            file_name: File path or supported storage URL.
            layout: Table layout to use; auto selects an appropriate representation.
            dimension_columns: Columns defining the hierarchy of variable dimensions.
            simulation_column: Column identifying the simulation index.
            event_column: Column identifying individual events within a simulation.
            values_column: Column containing the variable values.
            storage_options: Options passed to the storage filesystem.
        """
        from ..storage import open_file

        frame = self.to_dataframe(
            layout=layout,
            dimension_columns=dimension_columns,
            simulation_column=simulation_column,
            event_column=event_column,
            values_column=values_column,
        )
        with open_file(file_name, "wb", storage_options=storage_options) as output:
            frame.to_parquet(output, index=isinstance(frame.columns, pd.MultiIndex))

    @classmethod
    def from_parquet(
        cls,
        file_name: str | os.PathLike[str] | t.IO[t.Any],
        dim_name: str | None = None,
        values_column: str = "value",
        simulation_column: str | None = "Simulation",
        *,
        dimension_columns: t.Sequence[str] | None = None,
        event_column: str = "Event",
        n_sims: int | None = None,
        storage_options: t.Mapping[str, t.Any] | None = None,
        couple: bool = True,
    ) -> ProteusVariable[t.Any]:
        """Read ordinary Parquet, including nested pandas MultiIndex columns.

        Args:
            file_name: File path or supported storage URL.
            dim_name: Name of the dimension used for the result.
            values_column: Column containing the variable values.
            simulation_column: Column identifying the simulation index.
            dimension_columns: Columns defining the hierarchy of variable dimensions.
            event_column: Column identifying individual events within a simulation.
            n_sims: Number of simulations on the scenario axis.
            storage_options: Options passed to the storage filesystem.
            couple: Whether to couple restored stochastic leaves.

        Returns:
            Variable constructed from the Parquet table, with scenario coupling when
            requested.
        """
        from ..storage import open_file

        with open_file(file_name, "rb", storage_options=storage_options) as input_file:
            frame: pd.DataFrame = pd.read_parquet(input_file)
        return cls.from_dataframe(
            frame,
            dim_name,
            values_column,
            simulation_column,
            dimension_columns=dimension_columns,
            event_column=event_column,
            n_sims=n_sims,
            couple=couple,
        )
