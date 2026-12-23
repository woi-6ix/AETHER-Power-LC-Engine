`timescale 1ns/1ps
// Independent serial stimulus and mid-bit sampler. No shared UART or CRC implementation.
module uart_tb #(parameter integer DIV=8);
    reg clk=0, rst_n=0, uart_rx_pin=1;
    wire uart_tx_pin;
    wire [5:0] led_n;
    localparam TIMEOUT=DIV*24;
    reg [7:0] packets [0:2225]; // 3 x (732-byte request + 10-byte response)
    reg [7:0] extended_packets [0:5767]; // bad count then two request/reply pairs
    integer i,j,idx,launches=0;
    always #5 clk=~clk;
    aether_top #(.DIV(DIV),.TIMEOUT(TIMEOUT)) dut(.*);
    always @(posedge clk) if(dut.start) launches=launches+1;

    task automatic push(input [7:0] value);
        integer bitno;
        begin
            uart_rx_pin=0;
            repeat(DIV) @(negedge clk);
            for(bitno=0;bitno<8;bitno=bitno+1) begin
                uart_rx_pin=value[bitno];
                repeat(DIV) @(negedge clk);
            end
            uart_rx_pin=1;
            repeat(DIV) @(negedge clk);
        end
    endtask
    task automatic check_byte(input [7:0] expected);
        integer bitno;
        reg [7:0] got;
        begin
            @(negedge uart_tx_pin);
            repeat(DIV+DIV/2) @(negedge clk);
            for(bitno=0;bitno<8;bitno=bitno+1) begin
                got[bitno]=uart_tx_pin;
                repeat(DIV) @(negedge clk);
            end
            if(uart_tx_pin!==1 || got!==expected)
                $fatal(1,"UART byte %h expected %h, bad stop %b",got,expected,!uart_tx_pin);
        end
    endtask
    initial begin
        repeat(DIV*117000+100000) @(posedge clk);
        $fatal(1,"UART simulation timeout");
    end
    initial begin
        $readmemh("build/uart.hex",packets);
        $readmemh("build/extended.hex",extended_packets);
        repeat(8) @(negedge clk);
        rst_n=1;
        repeat(12) @(negedge clk);
        if (uart_tx_pin!==1 || led_n[5:2]!==4'hf) $fatal(1,"Unsafe reset");
        push(8'ha7);push(8'h54);push(8'h18);
        repeat(TIMEOUT+DIV) @(negedge clk);
        if(led_n[5]!==0 || launches!=0) $fatal(1,"Timeout did not abort");
        rst_n=0;
        repeat(8) @(negedge clk);
        rst_n=1;
        repeat(12) @(negedge clk);
        if (led_n[5]!==1) $fatal(1,"Fault stayed on after reset");
        uart_rx_pin=0;
        repeat(10*DIV) @(negedge clk);
        uart_rx_pin=1;
        repeat(15*DIV) @(negedge clk);
        if(led_n[5]!==0 || launches!=0) $fatal(1,"Bad stop handling");
        rst_n=0;
        repeat(8) @(negedge clk);
        rst_n=1;
        repeat(12) @(negedge clk);
        if (led_n[5]!==1) $fatal(1,"Fault stayed on before CRC test");
        for(i=0;i<731;i=i+1) push(packets[i]);
        push(packets[731]^8'h01);
        repeat(20) @(negedge clk);
        if(led_n[5]!==0 || launches!=0) $fatal(1,"Bad CRC was accepted");
        for(j=0;j<3;j=j+1) begin
            idx=j*742;
            for(i=0;i<732;i=i+1) push(packets[idx+i]);
            for(i=732;i<742;i=i+1) check_byte(packets[idx+i]);
            repeat(2*DIV) @(negedge clk);
            if(led_n[5]!==1 || led_n[4:2]!==~(3'b001<<j) || launches!=j+1)
                $fatal(1,"Status LED mismatch");
        end
        // A syntactically intact message with an invalid neighbor count.
        for (i=0;i<1916;i=i+1) push(extended_packets[i]);
        repeat(20) @(negedge clk);
        if (led_n[5]!==0 || launches!=3) $fatal(1,"Invalid count accepted");
        for (i=1916;i<3831;i=i+1) push(extended_packets[i]);
        push(extended_packets[3831]^8'h40);
        repeat(20) @(negedge clk);
        if (led_n[5]!==0 || launches!=3) $fatal(1,"Extended CRC was accepted");
        for (j=0;j<2;j=j+1) begin
            idx=1916+j*1926;
            for (i=0;i<1916;i=i+1) push(extended_packets[idx+i]);
            for (i=1916;i<1926;i=i+1) check_byte(extended_packets[idx+i]);
            repeat(2*DIV) @(negedge clk);
            if (led_n[5]!==1 || launches!=4+j) $fatal(1,"Extended response failed");
        end
        // The next legacy frame must still work.
        for(i=0;i<732;i=i+1) push(packets[i]);
        for(i=732;i<742;i=i+1) check_byte(packets[i]);
        if (launches!=6) $fatal(1,"Legacy mode failed after changing modes");
        $display("PASS UART divider %0d: 6 replies, reset, bad stop, timeout, count, CRCs and recovery",DIV);
        $finish;
    end
endmodule
