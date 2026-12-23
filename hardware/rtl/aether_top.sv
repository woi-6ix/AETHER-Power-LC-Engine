`timescale 1ns/1ps
// Tang Nano 9K. A request is a complete window, model, limit and optional veto.
// Stop-and-wait USB-UART. A bad frame cannot start a computation.
module aether_top #(parameter integer DIV=234, TIMEOUT=13500000)(
    input wire clk, rst_n, uart_rx_pin,
    output wire uart_tx_pin, output wire [5:0] led_n
);
    reg [3:0] startup = 0;
    always @(posedge clk) startup <= {startup[2:0], rst_n};
    wire rst = !(&startup[3:2]);
    reg [24:0] beat;
    always @(posedge clk) if (rst) beat<=0; else beat<=beat+1'b1;

    function automatic [7:0] crc8(input [7:0] check, input [7:0] d);
        reg [7:0] v;
        integer j;
        begin
            v=check^d;
            for (j=0;j<8;j=j+1)
                v=v[7] ? ((v<<1)^8'h07) : (v<<1);
            crc8=v;
        end
    endfunction

    localparam SYNC_A=0, SYNC_B=1, TAG=2, LO=3, HI=4, CHECK=5, RUN=6, SEND=7;
    reg [2:0] state;
    reg [23:0] idle_ticks;
    reg [7:0] tag, crc, lo_byte;
    reg [9:0] addr;
    reg extended;
    wire invalid;
    reg fault, have_result;
    reg [3:0] count;
    reg [47:0] reply;
    wire [7:0] received;
    wire ready, bad, busy, done;
    wire [1:0] action;
    wire signed [39:0] score;
    wire send = state==SEND && !busy;
    wire [7:0] tx_byte = count==0 ? 8'h54 : count==1 ? 8'ha7 :
        count==2 ? tag : count==9 ? crc : reply[7:0];
    wire wr = ready && state==HI;
    wire start = state==CHECK && ready && received==crc && !invalid;
    uart_rx #(.DIV(DIV)) rx0(clk, rst, uart_rx_pin, ready, bad, received);
    uart_tx #(.DIV(DIV)) tx0(clk, rst, send, tx_byte, busy, uart_tx_pin);
    hybrid_core core(clk, rst, wr, start, extended, addr, {received,lo_byte}, done, score, action, invalid);
    assign led_n = ~{fault, have_result && action==2, have_result && action==1,
                     have_result && action==0, state!=SYNC_A || busy, beat[24]};

    always @(posedge clk) begin
        if (rst) begin
            state <= SYNC_A;
            extended <= 0;
            fault <= 0;
            have_result <= 0;
            idle_ticks <= 0;
        end else if (state==RUN) begin
            if (done) begin
                reply <= {6'b0, action, score};
                count <= 0;
                crc <= 0;
                state <= SEND;
                have_result <= 1;
            end
        end else if (state==SEND) begin
            if (!busy) begin
                if (count>=2) crc <= crc8(crc,tx_byte);
                if (count>=3) reply <= reply>>8;
                if (count==9) state <= SYNC_A;
                count <= count+1'b1;
            end
        end else if (bad || (state!=SYNC_A && !ready && idle_ticks==TIMEOUT-1)) begin
            state <= SYNC_A;
            fault <= 1;
            have_result <= 0;
            idle_ticks <= 0;
        end else if (ready) begin
            idle_ticks <= 0;
            case (state)
                SYNC_A: if (received==8'ha7) begin
                    state <= SYNC_B;
                    have_result <= 0;
                end
                SYNC_B: begin
                    extended <= received==8'h5b;
                    state <= (received==8'h54 || received==8'h5b) ? TAG :
                             received==8'ha7 ? SYNC_B : SYNC_A;
                end
                TAG: begin
                    tag <= received;
                    crc <= crc8(extended ? crc8(0,8'h5b) : 0,received);
                    addr <= 0;
                    state <= LO;
                end
                LO: begin
                    lo_byte <= received;
                    crc <= crc8(crc,received);
                    state <= HI;
                end
                HI: begin
                    crc <= crc8(crc,received);
                    state <= addr==(extended ? 955 : 363) ? CHECK : LO;
                    addr <= addr+1'b1;
                end
                CHECK: begin
                    fault <= !start;
                    state <= start ? RUN : SYNC_A;
                end
                default: state <= SYNC_A;
            endcase
        end else if (state!=SYNC_A) idle_ticks <= idle_ticks+1'b1;
    end
endmodule
