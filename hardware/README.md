# Tang Nano 9K hardware lab

Open [the pin schematic, logic diagram and test instructions](../docs/AETHER_Tang_Nano_9K.pdf). Start with the onboard USB bridge. No external UART, external power, RISC-V software, soldering or extra wiring is needed for this design.

## Board identity and pin constraints

The target is **Sipeed Tang Nano 9K**, chip **GW1NR-LV9QN88PC6/I5**, device GW1NR-9C. The open-source tools use family **GW1N-9C** with the complete part number above. Verify the board and chip markings before programming. The GW1NR can implement a RISC-V soft processor in its logic. AETHER uses dedicated SystemVerilog instead. Training, normalization, IESO parsing and the optional risk estimate run on the PC.

| Port | Package pin | Electrical standard | Purpose |
|---|---:|---|---|
| clk | 52 | LVCMOS33 | U16 oscillator, 27 MHz |
| rst_n | 3 | LVCMOS18 | Active-low button, startup synchronizer |
| uart_rx_pin | 18 | LVCMOS33 | FPGA receives from BL702 TX |
| uart_tx_pin | 17 | LVCMOS33 | FPGA transmits to BL702 RX |
| led_n[0] | 10 | LVCMOS18 | LED1 heartbeat, about 0.80 cycles/s |
| led_n[1] | 11 | LVCMOS18 | LED2 receiving, computing or replying |
| led_n[2] | 13 | LVCMOS18 | LED3 PASS |
| led_n[3] | 14 | LVCMOS18 | LED4 BID |
| led_n[4] | 15 | LVCMOS18 | LED5 OFFER |
| led_n[5] | 16 | LVCMOS18 | LED6 serial fault |

All six LEDs light on logic low. Match pin 3 by signal, since switch designators and net names can disagree. Pin 4 has a JTAG selection function. The design leaves it alone. Do not drive 1.8 V pins with 3.3 V. Leave other peripherals disconnected for first use. The [CST](board/tang9k.cst) is authoritative for pin assignments. The [SDC](board/tang9k.sdc) describes the same 37.037 ns clock for a vendor IDE. The tested open-source build uses the CST and nextpnr’s 27 MHz constraint.

## First test

From the project root, `python board.py` checks the host and saved packets with standard Python only. Choose an actual UART port only after loading the image. The USB cable must carry data. On Windows use the [openFPGALoader installation instructions](https://trabucayre.github.io/openFPGALoader/guide/first-steps.html) or an environment that includes the loader. A standard Python 3.12 installation suffices for these examples.

```powershell
py -3.12 board.py
Get-FileHash hardware/release/aether.fs -Algorithm SHA256
openFPGALoader -b tangnano9k --detect
```

Verify the board identity and [image digest](release/SHA256SUMS). Continue on the matching device. The command below loads volatile SRAM. Power cycling reloads the previous flash image. No flash programming is part of this workflow.

```powershell
openFPGALoader -b tangnano9k hardware/release/aether.fs
py -3.12 -m pip install pyserial==3.5
py -3.12 -m serial.tools.list_ports -v
```

The commands below exercise standalone LSTM. See [extended commands](#extended-lc--hmm-and-lstm-commands) for LC + HMM and the three-model blend. Substitute the port belonging to the board. On Linux or macOS use `python3` and the enumerated device name. Do not use a guessed port. Close any serial terminal using it first.

```powershell
py -3.12 board.py --port COM5 --date 2026-12-22 --he 19
py -3.12 board.py --port COM5
py -3.12 board.py --port COM5 --filter
```

The standalone LSTM test expects +5.7597 CAD/MWh and BID. The full plain run expects 20 passes, 12 bids and 76 offers. With the filter, expect 51 passes, 12 bids and 45 offers. A timeout, bad checksum, wrong tag or integer mismatch stops the test. A good frame clears LED6. If the clock LED does not blink, check the data cable, target selection and SRAM loading. If LED6 lights, press and release the pin 3 button, then check the correct USB port and settings. Never clear a mismatch by trusting an unchecked response.

## Verification and build

The testbench uses Icarus Verilog with SystemVerilog enabled. Put `iverilog` and `vvp` on PATH. The following commands also work before fitting the model by using the saved cases.

```powershell
py -3.12 verify.py --full
py -3.12 -m venv .eda
.\.eda\Scripts\Activate.ps1
python -m pip install -r requirements-fpga.txt
python build_fpga.py
```

On Linux or macOS create the environment with `python3.12 -m venv .eda` and activate it using `source .eda/bin/activate`. On Windows where activation is restricted, add the local scripts folder to the session using `$env:Path = "$PWD\.eda\Scripts;$env:Path"` and use `.\.eda\Scripts\python.exe` explicitly. The first YoWASP invocation may take several minutes. The build writes to `build/`, never contacts a board and never changes the supplied release. For native tools on PATH, use `python build_fpga.py --native` with recent Yosys, nextpnr-himbaechel and gowin_pack.

The supplied [SRAM image](release/aether.fs) was built twice with identical SHA-256 results using the pinned toolchain and seed 918. [Post-route JSON](release/route.json) reports 3,724/8,640 LUT4s, 1,613/6,480 flip-flops, 5/26 BSRAM blocks and 5/20 18×18 multipliers. The design uses block RAM for the training rows, LSTM input and parameter memory, activations and log table. It uses neither PSRAM nor a PLL. Use the JSON for resource counts after routing.

The 27 MHz clock constraint passed with an estimated maximum of 45.53 MHz. The [RTL test log](release/simulation.txt) covers 155 independent cases for each new mode, 270 standalone LSTM cases and 1,118 reference ridge cases. Each new mode checks 108 historical requests, 40 stress frames and seven tie and threshold cases. The testbench compares the selected median, filtered probability, HMM spread, final sum and action. UART tests at dividers 8 and 234 check legacy and extended frames, malformed inputs, reset and recovery. The ridge reference is simulation-only. These are software tests. Physical USB performance, timing and power remain unmeasured.

## Extended LC + HMM and LSTM commands

Use this release’s image with the updated host. The original `board.py` default is still the LSTM. Load the SRAM image above before specifying a serial port. Omit `--port COM5` to check the host without a board. The earlier v0.2 SRAM file does not implement either extended mode.

```powershell
py -3.12 board.py --mode pair --port COM5 --date 2026-12-22 --he 19
py -3.12 board.py --mode pair --port COM5
py -3.12 board.py --mode hybrid --port COM5
```

On the historical HE19 example the pair should return −7.6815 CAD/MWh and OFFER. The three-model blend should return −3.2011 and OFFER. In 108 requests expect 3 passes, 0 bids and 105 offers for `pair`, or 4 passes, 3 bids and 101 offers for `hybrid`. Use `--cases path/to/hybrid_requests.json` to replay saved paper inputs. A host-only command verifies saved inputs against the integer Python implementation. Actual HDL comparisons require `verify.py` or a board.

The PC trains the HMM and LSTM, scales the features, forms Gaussian likelihoods and conditional means, and selects a complete training history. The FPGA computes the following steps from scratch after a valid frame.

1. Filter D−1 and D with a two-state Markov transition and likelihood update. A 15-step divider normalizes each posterior. Combine the conditional spreads with the filtered state probabilities.
2. For each historical row, sum eight log-distance terms. Use Q11 features clipped to ±6 and a 1,024-entry ROM with a Q14 base and 8-bit step for linear interpolation. Keep seven labels in stable distance order, preferring older rows at ties. Sort them by signed value and take the median.
3. Optionally evaluate the LSTM concurrently. Compare the sum of the model forecasts to the threshold multiplied by two or three. Equality gives PASS. The raw reply keeps the sum for precision.

| Extended request field | Zero-based payload words |
|---|---|
| Original window, weights and threshold | 0–362 |
| Mode, 0 for three models or 1 for LC + HMM | 363 |
| Historical row count, 7 through 64 | 364 |
| Last filtered high-state probability or −1 to reset | 365 |
| Low-to-high and high-to-high probabilities | 366–367 |
| Relative high-state likelihoods for D−1 and D | 368–369 |
| Low and high state spread means | 370–371 |
| Current eight normalized LC inputs | 372–379 |
| Up to 64 rows, oldest first, eight inputs and one spread per row. Pad unused rows with zero | 380–955 |

The 1,916-byte extended request starts with A7 5B and an 8-bit tag. Send 956 little-endian 16-bit words followed by CRC-8 covering 5B, tag and payload. The same ten-byte reply format serves all modes. Extended mode uses a signed integer score divided by 1,048,576 for the pair and 1,572,864 for three models. The `--filter` flag only applies to standalone LSTM. Probability units are 1/16,384 with strictly interior transitions. State means and historical spreads are signed Q4, ranging from −2,048 through 2,047.9375 CAD/MWh. Out-of-range rounded operands stop export. Do not clip realized P&L to that range.

[RTL](rtl/hybrid_core.sv) needs at most 3,150 clocks for LC + HMM at 64 rows and 10,032 for all three models, about 0.117 and 0.372 ms at 27 MHz. Sending and receiving 1,926 bytes at nominal 115200 baud takes about 167.2 ms before USB and host overhead. The serial link dominates this configuration. The test has no evidence of an end-to-end speedup.

## Original LSTM data path and request format

1. Each request starts with fresh recurrent state. The PC supplies the seven daily feature rows and one trained model. A single MAC evaluates the input, forget, candidate and output gates for each hidden unit. All four new hidden values commit together.
2. Signed 16-bit operands use 12 fractional bits. Input clipping happens after training-only standardization. The core forms signed 32-bit products and 40-bit sums. Each activation uses symmetry and a 512-entry positive table sampled at intervals of 1/64. The lookup index rounds to nearest with saturation at 511. The cell and hidden products round down by arithmetic shifts. The output is in normalized units multiplied by 2²⁴. Divide the raw integer by 524,288 for CAD/MWh.
3. The final comparator uses a strict, symmetric threshold. When enabled on the host, the quantile flag can suppress a sale. No trading process consumes the LED or UART result.

UART uses 115200 baud, 8-N-1, idle high and no flow control. Use one request at a time. The decoder abandons an incomplete request after 0.5 seconds of inactivity. A bad stop bit or CRC discards the frame. CRC-8 uses polynomial 0x07, initial value 0, no reflection or final XOR. It covers the tag through the last body byte. All multibyte fields are little-endian.

| Request content | Location |
|---|---|
| Sync A7 54, 8-bit tag | First 3 bytes |
| 7 × 12 normalized features, oldest first | Payload words 0–83 |
| Per unit, four gates each with 12 input weights, 4 recurrent weights and combined bias | Words 84–355 |
| Four head weights and bias | Words 356–360 |
| Unsigned 32-bit absolute threshold in raw score units | Words 361–362 |
| Veto flag, 0 or 1 | Word 363 |
| CRC-8 | Last byte, total 732 bytes |

Reply bytes are 54 A7, echoed tag, five-byte signed score, one-byte action (0 pass, 1 bid, 2 offer), CRC-8. Ten bytes total. The simulation measures 10,029 clocks from accepted start to done, about 0.371 ms at 27 MHz. Transferring 742 bytes at nominal 8-N-1 takes about 64.4 ms before USB overhead. Use the measured median and maximum printed by the board script for real round trips. A speedup has not been established.

## Primary references

- [Sipeed board specifications](https://wiki.sipeed.com/tang9k), [official UART pin example](https://github.com/sipeed/TangNano-9K-example/blob/main/uart/src/top.cst), [3672 schematic](https://dl.sipeed.com/TANG/Nano%209K/2_Schematic/Tang_Nano_9k_3672_Schematic.pdf) and [3674 schematic](https://dl.sipeed.com/TANG/Nano%209K/2_Schematic/Tang_nano_9K_3674_schematics.pdf). Inspect the U5 and BL702 sheets. To cache both complete PDFs from Sipeed, run `python hardware/vendor_drawings.py`. The helper verifies both against the reviewed file hashes.
- [Gowin GW1NR documentation](https://www.gowinsemi.com/en/document/main/database/1781/) lists the DS117 device data sheet, UG803 pinout, UG119 package guide and UG284 schematic manual.
- [Apicula family settings](https://github.com/YosysHQ/apicula/wiki/Nextpnr%E2%80%90Himbaechel-Gowin) and [openFPGALoader board list](https://trabucayre.github.io/openFPGALoader/compatibility/board.html).
