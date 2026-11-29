"""Read a labeled cohort from a bounded UTF-8 CSV upload."""

import csv
import io

import numpy as np

from ..domain import MAX_COLUMNS, MAX_COLUMN_NAME_LENGTH, MAX_ROWS, InvalidInput


def read_dataset(data, mapping, cohort, include_groups):
    labels = []
    features = mapping["feature_columns"]
    group_names = mapping["group_columns"] if include_groups else []
    groups = {name: [] for name in group_names}
    values = np.empty((MAX_ROWS, len(features)), dtype=np.float32)
    try:
        with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, strict=True)
            header = next(reader, [])
            if (not header or len(header) > MAX_COLUMNS or len(set(header)) != len(header)
                    or any(not 1 <= len(name) <= MAX_COLUMN_NAME_LENGTH for name in header)):
                raise InvalidInput(f"{cohort} CSV needs 1–{MAX_COLUMNS} unique names of up to {MAX_COLUMN_NAME_LENGTH} characters.")
            positions = {name: index for index, name in enumerate(header)}
            required = list(dict.fromkeys([mapping["target"], *features, *group_names]))
            missing = [name for name in required if name not in positions]
            if missing:
                raise InvalidInput(f"{cohort} CSV is missing required columns: {', '.join(missing)}.")
            indices = [positions[name] for name in features]
            target = positions[mapping["target"]]
            for row in reader:
                if not row:
                    continue
                index = len(labels)
                if index == MAX_ROWS:
                    raise InvalidInput(f"{cohort} CSV exceeds {MAX_ROWS:,} records.")
                if len(row) != len(header):
                    raise InvalidInput(f"{cohort} CSV record {reader.line_num} has the wrong number of fields.")
                label = row[target]
                if not label or len(label) > 100:
                    raise InvalidInput(f"{cohort} CSV record {reader.line_num} has an empty or long label.")
                try:
                    values[index] = [float(row[position]) for position in indices]
                except (ValueError, OverflowError) as error:
                    raise InvalidInput(f"{cohort} CSV record {reader.line_num} has nonnumeric model input.") from error
                labels.append(label)
                for name in group_names:
                    value = row[positions[name]]
                    if len(value) > 100:
                        raise InvalidInput(f"{cohort} CSV subgroup values cannot exceed 100 characters.")
                    groups[name].append(value)
    except (csv.Error, UnicodeError) as error:
        raise InvalidInput(f"{cohort} dataset is not valid UTF-8 CSV.") from error
    if not labels:
        raise InvalidInput(f"{cohort} CSV needs at least one data row.")
    if not np.isfinite(values[:len(labels)]).all():
        raise InvalidInput(f"{cohort} CSV model inputs must be finite float32 values.")
    return values[:len(labels)], np.asarray(labels), groups
