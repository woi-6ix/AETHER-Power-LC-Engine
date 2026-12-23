`timescale 1ns/1ps
// Extended commands share the legacy LSTM. The daily HMM and same-hour
// Lorentzian search start from the current frame, independently of the last one.
module hybrid_core (
    input wire clk, rst, wr, start, extended,
    input wire [9:0] addr,
    input wire [15:0] data,
    output wire done,
    output wire signed [39:0] score,
    output wire [1:0] action,
    output reg invalid
);
    reg pair_only;
    reg [31:0] limit;
    reg [6:0] count;
    reg [15:0] initial_p;
    reg [14:0] a, b, e0, e1;
    reg signed [15:0] lo, hi;
    reg signed [15:0] query [0:7];
    reg signed [15:0] mem [0:1023];
    reg signed [15:0] rd;
    reg [9:0] ptr;
    wire signed [15:0] operand = data;
    reg [3:0] column_no;
    wire outside = operand < -16'sd12288 || operand > 16'sd12288;
    always @(posedge clk) begin
        rd <= mem[ptr];
        if (wr && addr>=380) mem[addr] <= data;
        if (rst) invalid <= 0;
        else if (wr) begin
            if (addr==0) invalid <= 0;
            if (addr==361) limit[15:0] <= data;
            if (addr==362) limit[31:16] <= data;
            if (extended) case (addr)
                363: begin pair_only <= data[0]; if (data>1) invalid <= 1; end
                364: begin count <= data[6:0]; if (data<7 || data>64) invalid <= 1; end
                365: begin initial_p <= data; if (data>16384 && data!=16'hffff) invalid <= 1; end
                366: begin a <= data[14:0]; if (data==0 || data>=16384) invalid <= 1; end
                367: begin b <= data[14:0]; if (data==0 || data>=16384) invalid <= 1; end
                368: begin e0 <= data[14:0]; if (data>16384) invalid <= 1; end
                369: begin e1 <= data[14:0]; if (data>16384) invalid <= 1; end
                370: lo <= data;
                371: begin hi <= data; column_no <= 0; end
                default: if (addr>=372 && addr<380) begin
                    query[addr-372] <= data;
                    if (outside) invalid <= 1;
                end else if (addr>=380) begin
                    if (column_no!=8 && outside) invalid <= 1;
                    column_no <= column_no==8 ? 0 : column_no+1'b1;
                end
            endcase
        end
    end

    wire ldone;
    wire [1:0] lact;
    wire signed [39:0] lscore;
    wire launch = start && (!extended || !pair_only);
    lstm_core lstm(clk, rst, wr && addr<364, launch, addr[8:0], data, ldone, lscore, lact);

    localparam IDLE=0, PREDICT=1, PRIOR=2, JOINT=3, NORM=4, DIVIDE=5,
        WEIGHT=6, STATE_SUM=7, FETCH=8, DELTA=9, LOOKUP=10, INTERP=11,
        ADD=12, LABEL=13, INSERT=14, SORT=15, MERGE=16, FINAL=17;
    reg [4:0] state;
    reg second, gap;
    reg [14:0] p, prior;
    wire [14:0] evidence = second ? e1 : e0;
    reg [28:0] part0, part1;
    wire [28:0] sum = part0 + part1;
    reg [29:0] remainder, denominator;
    reg [3:0] idx;
    wire ge = remainder >= denominator;
    wire [29:0] diff = remainder - denominator;
    reg signed [31:0] cost0, cost1, hmm;
    wire signed [15:0] high_weight = {1'b0,p};
    wire signed [15:0] low_weight = 16'sd16384 - high_weight;

    // log1p on |difference|. Each entry has the Q14 base and one unsigned step.
    reg [23:0] lut [0:1023];
    initial $readmemh("hardware/rtl/log1p.hex", lut);
    reg [23:0] sample;
    reg [14:0] magnitude;
    always @(posedge clk) sample <= lut[magnitude[14:5]];
    reg [2:0] f, slot, pass_no;
    wire signed [15:0] delta = rd - query[f];
    reg [15:0] base;
    reg [12:0] correction;
    reg [18:0] distance;
    reg [6:0] row_no;
    reg [18:0] best [0:6];
    reg signed [15:0] labels [0:6];
    reg signed [15:0] candidate;
    reg shifting;
    reg ready_lstm, valid;
    reg signed [39:0] total, bound;
    reg [1:0] choice;
    assign done = extended ? valid : ldone;
    assign score = extended ? total : lscore;
    assign action = extended ? choice : lact;
    wire signed [39:0] lc_scaled = {{9{labels[3][15]}},labels[3],15'b0};
    wire signed [39:0] hmm_scaled = {{7{hmm[31]}},hmm,1'b0};
    wire signed [39:0] gate = {8'b0,limit};
    integer j;
    always @(posedge clk) begin
        valid <= 0;
        if (rst) begin
            state <= IDLE;
            ready_lstm <= 0;
            choice <= 0;
        end else begin
            if (ldone) ready_lstm <= 1;
            case (state)
                IDLE: if (start && extended) begin
                    ready_lstm <= pair_only;
                    p <= initial_p[14:0];
                    gap <= initial_p==16'hffff;
                    second <= 0;
                    for (j=0;j<7;j=j+1) begin
                        best[j] <= 19'h7ffff;
                        labels[j] <= 0;
                    end
                    ptr <= 380;
                    row_no <= 0;
                    f <= 0;
                    distance <= 0;
                    state <= PREDICT;
                end
                // Forward update for D-1, then D. Transitions lie strictly in (0,1).
                PREDICT: begin
                    part0 <= (15'd16384 - p) * a;
                    part1 <= p * b;
                    state <= PRIOR;
                end
                PRIOR: begin
                    prior <= gap ? 15'd8192 : sum[28:14];
                    gap <= 0;
                    state <= JOINT;
                end
                JOINT: begin
                    part1 <= prior * evidence;
                    part0 <= (15'd16384 - prior) * (15'd16384 - evidence);
                    state <= NORM;
                end
                NORM: begin
                    remainder <= part1;
                    denominator <= sum;
                    idx <= 14;
                    state <= DIVIDE;
                end
                DIVIDE: begin
                    p[idx] <= ge;
                    remainder <= (ge ? diff : remainder) << 1;
                    idx <= idx - 1'b1;
                    if (idx==0) begin
                        state <= second ? WEIGHT : PREDICT;
                        second <= 1;
                    end
                end
                WEIGHT: begin
                    cost0 <= low_weight * lo;
                    cost1 <= high_weight * hi;
                    state <= STATE_SUM;
                end
                STATE_SUM: begin
                    hmm <= cost0 + cost1;
                    state <= FETCH;
                end
                FETCH: state <= DELTA;
                DELTA: begin
                    magnitude <= delta[15] ? -delta : delta;
                    ptr <= ptr + 1'b1;
                    state <= LOOKUP;
                end
                LOOKUP: state <= INTERP;
                INTERP: begin
                    base <= sample[23:8];
                    correction <= sample[7:0] * magnitude[4:0] + 13'd16;
                    state <= ADD;
                end
                ADD: begin
                    distance <= distance + base + correction[12:5];
                    f <= f + 1'b1;
                    state <= f==7 ? LABEL : FETCH;
                end
                LABEL: begin
                    candidate <= rd;
                    ptr <= ptr + 1'b1;
                    slot <= 0;
                    shifting <= 0;
                    state <= INSERT;
                end
                // Scan oldest first. Shift the entire suffix after the first
                // strictly greater distance, preserving ties in input order.
                INSERT: begin
                    if (shifting || distance < best[slot]) begin
                        best[slot] <= distance;
                        labels[slot] <= candidate;
                        distance <= best[slot];
                        candidate <= labels[slot];
                        shifting <= 1;
                    end
                    if (slot==6) begin
                        distance <= 0;
                        slot <= 0;
                        row_no <= row_no + 1'b1;
                        pass_no <= 0;
                        state <= (row_no+1'b1 == count) ? SORT : FETCH;
                    end else slot <= slot + 1'b1;
                end
                SORT: begin
                    if (labels[slot] > labels[slot+1'b1]) begin
                        labels[slot] <= labels[slot+1'b1];
                        labels[slot+1'b1] <= labels[slot];
                    end
                    if (slot==5) begin
                        slot <= 0;
                        pass_no <= pass_no + 1'b1;
                        if (pass_no==5) state <= MERGE;
                    end else slot <= slot + 1'b1;
                end
                // Compare sums to multiplied thresholds to avoid rounding a mean.
                MERGE: if (ready_lstm) begin
                    total <= lc_scaled + hmm_scaled + (pair_only ? 40'sd0 : lscore);
                    bound <= (gate <<< 1) + (pair_only ? 40'sd0 : gate);
                    state <= FINAL;
                end
                FINAL: begin
                    choice <= total>bound ? 1 : total < -bound ? 2 : 0;
                    valid <= 1;
                    state <= IDLE;
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
