ReInsPIRe parameters and analytical communication

The profile uses centered 16-bit words and two 17-bit packing digits.
Selectors use 40 bits through 4096 rows and 42 bits above. Response masks use
25 bits through 32768 rows and 26 bits above; response bodies use 18 bits.

generate_costs.py derives communication.csv and reinspire.json from the eight
canonical accuracy sweeps. failure_model.py provides decoding-error estimates
under the noise model described in the paper appendix.
