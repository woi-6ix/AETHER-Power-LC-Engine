`timescale 1ns/1ps
// 8 data bits, no parity, one stop bit. 27 MHz / 234 = 115384.6 baud.
module uart_rx #(parameter integer DIV=234)(
    input wire clk, rst, rx,
    output reg ready, bad, output reg [7:0] byte_out
);
    reg [1:0] sync;
    reg [3:0] phase;
    reg [8:0] ticks;
    reg [7:0] buffer;
    always @(posedge clk) begin
        sync <= {sync[0],rx};
        ready <= 0;
        bad <= 0;
        if (rst) begin
            phase <= 0;
            sync <= 3;
        end else if (phase==0) begin
            if (!sync[1]) begin
                phase <= 1;
                ticks <= DIV/2-1;
            end
        end else if (ticks!=0) ticks <= ticks-1'b1;
        else begin
            ticks <= DIV-1;
            if (phase==1) phase <= sync[1] ? 0 : 2;
            else if (phase==10) begin
                ready <= sync[1];
                bad <= !sync[1];
                byte_out <= buffer;
                phase <= 0;
            end else begin
                buffer <= {sync[1],buffer[7:1]};
                phase <= phase+1'b1;
            end
        end
    end
endmodule

module uart_tx #(parameter integer DIV=234)(
    input wire clk, rst, send, input wire [7:0] byte_in,
    output wire busy, tx
);
    reg [9:0] frame;
    reg [3:0] bits_left;
    reg [8:0] ticks;
    assign busy = bits_left!=0;
    assign tx = busy ? frame[0] : 1'b1;
    always @(posedge clk) begin
        if (rst) bits_left <= 0;
        else if (!busy) begin
            if (send) begin
                frame <= {1'b1,byte_in,1'b0};
                bits_left <= 10;
                ticks <= DIV-1;
            end
        end else if (ticks!=0) ticks <= ticks-1'b1;
        else begin
            frame <= {1'b1,frame[9:1]};
            bits_left <= bits_left-1'b1;
            ticks <= DIV-1;
        end
    end
endmodule
