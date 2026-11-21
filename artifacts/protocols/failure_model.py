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

import math

def log_sinhc(x):
 if abs(x)<1e-4:return x*x/6
 return x + math.log1p(-math.exp(-2*x))-math.log(2*x)
def minimize(fn, hi=10):
 lo=1e-12; phi=(math.sqrt(5)-1)/2
 c=hi-phi*(hi-lo); d=lo+phi*(hi-lo)
 for _ in range(200):
  if fn(c)<fn(d): hi=d;d=c;c=hi-phi*(hi-lo)
  else:lo=c;c=d;d=lo+phi*(hi-lo)
 t=(lo+hi)/2
 return fn(t),t

from functools import lru_cache
from reinspire_profile import selector_bits, mask_bits

@lru_cache(None)
def word_log2(height, query_bits, response_mask_bits):
    """Tail estimate under independent uniform rounding and gadget digits."""
    g = 17
    packing = 2047*2*2048*(2**(2*g)/12)*40*2**-54
    truncation = 2047*2048*(2**(2*(52-2*g))/12)*(2/3)*2**-54
    mask = (2*2048/3)/12*4**(25-response_mask_bits)
    query = 2**-54*(40+2**(2*(52-query_bits))/12)*height*32768**2
    sigma = packing+truncation+mask+query+4
    mean = 2**-28*height*32768
    value, _ = minimize(lambda t: math.log(2)+sigma*t*t/2-(256-mean)*t+log_sinhc(64*t))
    return value/math.log(2)

def query_log2(hops):
    terms=[]
    for k,p,w in hops:
        lo,extra=divmod(k,p);height=lo+bool(extra)
        for h,count in [(lo,p-extra),(lo+1,extra)]:
            if count:
                terms.append(math.log2(count*((w+1)//2))+word_log2(h,selector_bits(height),mask_bits(height)))
    mx=max(terms)
    return mx+math.log2(sum(2**(t-mx) for t in terms))
