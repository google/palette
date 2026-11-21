# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration tuples that name selected results in figures, tables, and prose.

Palette is named by (Gamma, B, alpha) and Palette^2 by (Gamma, B_2, alpha_1, alpha_2), the tuples
the paper configures its indexes by. Baselines use their own parameters: Tiptoe (K), Pacmann
(T, beta) for walk steps and search width, and Amora (T, beta_v, beta_n).
"""
from fractions import Fraction


def _number(value):
    return f'{float(value):g}'


def _factor(value):
    """Budgets and candidate factors below one are reciprocal powers of two; print them as fractions."""
    value = float(value)
    if 0 < value < 1:
        fraction = Fraction(value).limit_denominator(1024)
        if float(fraction) == value:
            return f'{fraction.numerator}/{fraction.denominator}'
    return _number(value)


def tex_tuple(values, tight=False):
    """Format values as a TeX math tuple such as $(4, 48, 1)$; tight drops the space after commas."""
    separator = '{,}' if tight else ', '
    return '$(' + separator.join(v if isinstance(v, str) else _number(v) for v in values) + ')$'


def palette_key(row):
    """Numeric tuple for sorting and deduplicating Palette and Palette^2 configurations."""
    key = [float(row['budget_mib']), float(row['code_bytes']), float(row['alpha'])]
    if row['system'] == 'palette2':
        key.append(float(row['alpha2']))
    return tuple(key)


def palette_values(row):
    values = [_factor(row['budget_mib']), _number(row['code_bytes']), _factor(row['alpha'])]
    if row['system'] == 'palette2':
        values.append(_factor(row['alpha2']))
    return values


def baseline_values(system, manifest_config, online_rounds, search_width):
    """Return a baseline's tuple, or None when its run records no such setting."""
    try:
        if system == 'tiptoe':
            return [manifest_config['n_clusters']]
        if system == 'pacmann':
            return [manifest_config.get('steps', online_rounds), search_width]
        if system == 'amora':
            return [manifest_config['iterations'], manifest_config['bv'], manifest_config['bn']]
    except KeyError:
        return None
    return None


def encode(values):
    """Comma-free form for CSV rows that pgfplots also reads."""
    return '' if values is None else ';'.join(_number(v) for v in values)


def row_tuple(row, tight=False):
    """TeX tuple of a selected Palette, Palette^2, or baseline row."""
    if row['system'] in ('palette', 'palette2'):
        return tex_tuple(palette_values(row), tight)
    if not row.get('config'):
        raise ValueError(f"No configuration tuple recorded for {row['system']}")
    return tex_tuple([_number(v) for v in row['config'].split(';')], tight)
