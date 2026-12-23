`timescale 1ns/1ps
// One Q12 multiplier shared by 7 timesteps, 4 units and a linear readout.
// Load all 364 signed words while idle, then pulse start for one clock.
// All recurrent state is reset for EACH window. No dependence on packet order.
module lstm_core(
    input wire clk, rst, wr, start,
    input wire [8:0] addr,
    input wire [15:0] data,
    output reg done,
    output reg signed [39:0] score,
    output reg [1:0] action
);
    localparam IDLE=0, READ_X=1, READ_W=2, LOAD=3, WAIT_M=4, ADD=5,
        LOOKUP=6, GATE=7, FORGET=8, WAIT_F=9, INPUT_G=10, WAIT_I=11,
        CELL=12, CELL_LUT=13, OUT_G=14, WAIT_O=15, STORE=16, ADVANCE=17, FINISH=18;
    reg [4:0] state;
    reg [2:0] step;
    reg [1:0] unit_id, gate_id;
    reg [4:0] tap;
    reg [8:0] wp, xb;
    reg head;
    reg signed [15:0] mem [0:511];
    reg signed [15:0] rd;
    reg [31:0] limit;
    reg veto;
    wire [8:0] rp = (state == READ_X) ? xb + tap : wp;
    always @(posedge clk) begin
        if (wr) mem[addr] <= data;
        rd <= mem[rp];
        if (wr && addr == 361) limit[15:0] <= data;
        if (wr && addr == 362) limit[31:16] <= data;
        if (wr && addr == 363) veto <= |data;
    end

    reg signed [15:0] h [0:3], c [0:3], new_h [0:3];
    reg signed [15:0] gi, gf, gg, go, a, b;
    reg signed [31:0] prod;
    reg signed [39:0] acc;
    wire signed [39:0] prod_ext = {{8{prod[31]}}, prod};
    wire signed [39:0] total = acc + prod_ext;
    wire signed [39:0] bound = {8'b0, limit};
    always @(posedge clk) prod <= a * b;

    // One positive-half ROM, two functions. The argument is in Q24.
    reg [15:0] lut [0:1023];
    initial $readmemh("hardware/rtl/activation.hex", lut);
    wire [39:0] magnitude = acc[39] ? -acc : acc;
    wire [22:0] rounded = {1'b0, magnitude[39:18]} + magnitude[17];
    wire [8:0] index_lut = |rounded[22:9] ? 9'd511 : rounded[8:0];
    wire tanh_sel = state == CELL_LUT || gate_id == 2;
    reg neg, tanh_q;
    reg signed [15:0] rom_q;
    always @(posedge clk) begin
        rom_q <= lut[{tanh_sel, index_lut}];
        neg <= acc[39];
        tanh_q <= tanh_sel;
    end
    wire signed [15:0] act = !neg ? rom_q : (tanh_q ? -rom_q : 16'sd4096 - rom_q);

    integer k;
    always @(posedge clk) begin
        done <= 0;
        if (rst) begin
            state <= IDLE;
            score <= 0;
            action <= 0;
        end else case (state)
            IDLE: if (start) begin
                for (k=0; k<4; k=k+1) begin
                    h[k] <= 0;
                    c[k] <= 0;
                end
                step <= 0;
                unit_id <= 0;
                gate_id <= 0;
                tap <= 0;
                head <= 0;
                wp <= 84;
                xb <= 0;
                acc <= 0;
                state <= READ_X;
            end
            READ_X: state <= READ_W;
            READ_W: begin
                if (head) a <= tap == 4 ? 16'sd4096 : h[tap[1:0]];
                else if (tap < 12) a <= rd;
                else a <= tap == 16 ? 16'sd4096 : h[tap[1:0]];
                state <= LOAD;
            end
            LOAD: begin
                b <= rd;
                wp <= wp + 1'b1;
                state <= WAIT_M;
            end
            WAIT_M: state <= ADD;
            ADD: begin
                acc <= total;
                if (tap == (head ? 4 : 16)) begin
                    tap <= 0;
                    state <= head ? FINISH : LOOKUP;
                end else begin
                    tap <= tap + 1'b1;
                    state <= READ_X;
                end
            end
            LOOKUP: state <= GATE;
            GATE: begin
                case (gate_id)
                    0: gi <= act;
                    1: gf <= act;
                    2: gg <= act;
                    3: go <= act;
                endcase
                gate_id <= gate_id + 1'b1;
                acc <= 0;
                state <= gate_id == 3 ? FORGET : READ_X;
            end
            FORGET: begin
                a <= gf;
                b <= c[unit_id];
                state <= WAIT_F;
            end
            WAIT_F: state <= INPUT_G;
            INPUT_G: begin
                acc <= prod_ext;
                a <= gi;
                b <= gg;
                state <= WAIT_I;
            end
            WAIT_I: state <= CELL;
            CELL: begin
                // Arithmetic floor back into Q12. With 7 steps |c| <= 7.
                c[unit_id] <= total[27:12];
                acc <= {total[39:12],12'b0};
                state <= CELL_LUT;
            end
            CELL_LUT: state <= OUT_G;
            OUT_G: begin
                a <= go;
                b <= act;
                state <= WAIT_O;
            end
            WAIT_O: state <= STORE;
            STORE: begin
                new_h[unit_id] <= prod[27:12];
                unit_id <= unit_id + 1'b1;
                acc <= 0;
                state <= unit_id == 3 ? ADVANCE : READ_X;
            end
            ADVANCE: begin
                // Commit all four units together so no unit sees the current h early.
                for (k=0; k<4; k=k+1) h[k] <= new_h[k];
                if (step == 6) begin
                    head <= 1;
                    wp <= 356;
                end else begin
                    step <= step + 1'b1;
                    xb <= xb + 12;
                    wp <= 84;
                end
                state <= READ_X;
            end
            FINISH: begin
                score <= acc;
                action <= acc > bound ? 2'd1 : ((acc < -bound && !veto) ? 2'd2 : 2'd0);
                done <= 1;
                state <= IDLE;
            end
            default: state <= IDLE;
        endcase
    end
endmodule
