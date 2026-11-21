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

"""Vector representations for Palette indexing and evaluation."""

from palette.representations.base import Representation, sample_rows
from palette.representations.pca_tiptoe import (
    PCATiptoeRepresentation,
    pack_pca_rows,
    pca_project_block,
    pca_transform,
    quantize,
    unpack_pca_rows,
)
from palette.representations.pq import (
    Int8Tables,
    PQEncoder,
    PQRepresentation,
    dequantize_codebooks_int8,
    dequantize_projection_int8,
    eigenvalue_allocation,
    fit_pq,
    pad_to_multiple,
    pq_adc_scores,
    pq_client_bytes,
    pq_code_dtype,
    pq_encode,
    pq_encode_prepared,
    pq_lut,
    pq_reconstruct,
    prepare_pq_encoder,
    quantize_codebooks_int8,
    quantize_projection_int8,
)

__all__ = [
    "Int8Tables",
    "PCATiptoeRepresentation",
    "PQEncoder",
    "PQRepresentation",
    "Representation",
    "dequantize_codebooks_int8",
    "dequantize_projection_int8",
    "eigenvalue_allocation",
    "fit_pq",
    "pack_pca_rows",
    "pad_to_multiple",
    "pca_project_block",
    "pca_transform",
    "pq_adc_scores",
    "pq_client_bytes",
    "pq_code_dtype",
    "pq_encode",
    "pq_encode_prepared",
    "pq_lut",
    "pq_reconstruct",
    "prepare_pq_encoder",
    "quantize",
    "quantize_codebooks_int8",
    "quantize_projection_int8",
    "sample_rows",
    "unpack_pca_rows",
]
