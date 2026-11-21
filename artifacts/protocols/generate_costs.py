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

"""Generate communication costs and failure estimates for the released profile."""
import csv,json,math,sys,hashlib
from pathlib import Path
sys.dont_write_bytecode=True
from reinspire_profile import PROFILE_ID,hop_bytes
from failure_model import query_log2

ROOT=Path(__file__).resolve().parents[1]
DATASETS=('msmarco_tasb','sift1m_k100','sift10m_k100','sift100m_k100')

def main():
    out=[];inputs={}
    for dataset in DATASETS:
        for system,tail in [('palette','offline/payload/payload.csv'),('palette2','palette2/offline/palette2_payload.csv')]:
            path=ROOT/dataset/tail;source=path.relative_to(ROOT).as_posix();inputs[source]=hashlib.sha256(path.read_bytes()).hexdigest()
            with path.open(newline='') as f:
                for line,r in enumerate(csv.DictReader(f),2):
                    if r['status']!='complete':continue
                    if system=='palette':hops=[(int(r['K']),int(r['P']),int(r['H'])*int(r['B']))]
                    else:hops=[(int(r['K_1']),int(r['P_1']),int(r['W_1'])),(int(r['K_2']),int(r['P_2']),int(r['W_2']))]
                    current=[hop_bytes(*h) for h in hops]
                    assert sum(u+d for u,d in current)==int(r['reinspire_total_bytes'] if system=='palette' else r['online_bytes'])
                    out.append(dict(source=source,source_line=line,dataset=dataset,system=system,protocol_profile=PROFILE_ID,
                        upload_bytes=sum(u for u,d in current),download_bytes=sum(d for u,d in current),
                        decoded_words=sum(p*((w+1)//2) for k,p,w in hops),estimated_query_failure_log2=query_log2(hops)))
    destination=ROOT/'protocols'
    with (destination/'communication.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator='\n');writer.writeheader();writer.writerows(out)
    metadata=dict(profile_id=PROFILE_ID,degree=2048,main_modulus_bits=52,
        plaintext_bits=16,packing_digit_bits=17,packing_digits=2,key_bytes=53248,centered_words=True,
        query_bits=[40,42],query_threshold_rows=4096,response_mask_bits=[25,26],response_mask_threshold_rows=32768,response_body_bits=18,
        target_query_failure_log2=-40,estimated_max_query_failure_log2=max(r['estimated_query_failure_log2'] for r in out),
        failure_analysis='Noise-model estimate with independent uniform rounding and gadget digits; not an unconditional failure guarantee.',
        configurations=len(out),input_sha256=inputs)
    (destination/'reinspire.json').write_text(json.dumps(metadata,indent=2,sort_keys=True)+'\n')
    print(json.dumps({k:metadata[k] for k in ['profile_id','configurations','estimated_max_query_failure_log2']}))

if __name__=='__main__':main()
