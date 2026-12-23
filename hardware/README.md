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

Substitute the port belonging to the board. On Linux or macOS use `python3` and the enumerated device name. Do not use a guessed port. Close any serial terminal using it first.

```powershell
py -3.12 board.py --port COM5 --date 2026-12-22 --he 19
py -3.12 board.py --port COM5
py -3.12 board.py --port COM5 --filter
```

The first test expects +5.7597 CAD/MWh and BID. The full plain run expects 20 passes, 12 bids and 76 offers. With the filter, expect 51 passes, 12 bids and 45 offers. A timeout, bad checksum, wrong tag or integer mismatch stops the test. A good frame clears LED6. If the clock LED does not blink, check the data cable, target selection and SRAM loading. If LED6 lights, press and release the pin 3 button, then check the correct USB port and settings. Never clear a mismatch by trusting an unchecked response.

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

The supplied [SRAM image](release/aether.fs) was built twice with identical SHA-256 results using the pinned toolchain and seed 918. [Post-route JSON](release/route.json) reports 1,290/8,640 LUT4s, 723/6,480 flip-flops, 2/26 BSRAM blocks and 1/20 18×18 multipliers. The advertised 468 Kbit is 58.5 KiB of block RAM. One block stores input words and one stores activations. No PSRAM interface or PLL is used. The log lists unused PSRAM ports and an earlier LUT count during packing. Use the JSON for final figures.

The clock target passed. The estimated post-route maximum was 96.24 MHz for the internal path, with a 27 MHz operating clock. This estimate does not establish board timing, latency, throughput or power. [RTL simulation](release/simulation.txt) covered 108 plain and 108 filtered LSTM runs, 14 threshold cases and 40 randomized stress cases. Both UART tests covered all three actions, corrupt data, timeout and recovery. The original 13-tap ridge circuit passed 1,118 vectors independently. Only the LSTM design is in this bitstream.

## Data path and request format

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
