`timescale 1ns/1ps
// One signed pair per accepted edge. Host sends bias first, then 12 input taps.
// No reset between vectors. first starts a fresh dot product, last commits it.
// Both operands have 10 fractional bits. gate and score have 20.
module ridge_mac (
    input wire clk, input wire rst,
    input wire in_valid, input wire first, input wire last,
    input wire signed [17:0] x_in, input wire signed [17:0] w_in,
    input wire signed [47:0] gate,
    output reg out_valid, output reg signed [47:0] score,
    output reg [1:0] action
);
    reg signed [47:0] acc;
    wire signed [35:0] product = x_in * w_in;
    wire signed [47:0] extended_product = {{12{product[35]}}, product};
    wire signed [47:0] next_sum = (first ? 48'sd0 : acc) + extended_product;
    always @(posedge clk) begin
        if (rst) begin
            acc <= 0;
            score <= 0;
            action <= 0;
            out_valid <= 0;
        end else begin
            out_valid <= in_valid && last;
            if (in_valid) begin
                acc <= next_sum;
                if (last) begin
                    score <= next_sum;
                    action <= (next_sum > gate) ? 2'b01 :
                              (next_sum < -gate) ? 2'b10 : 2'b00;
                end
            end
        end
    end
endmodule
