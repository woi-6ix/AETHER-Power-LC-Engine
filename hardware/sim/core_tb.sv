`timescale 1ns/1ps
module core_tb;
    reg clk=0,rst=1,wr=0,start=0;
    reg [8:0] addr;
    reg [15:0] data;
    wire done;
    wire signed [39:0] score;
    wire [1:0] action;
    integer fd,i,n,code,cycles;
    reg signed [39:0] expected;
    always #5 clk=~clk;
    lstm_core dut(.*);
    initial begin
        fd=$fopen("build/core.txt","r");
        if (!fd) $fatal(1,"Missing vectors");
        repeat(2) @(negedge clk);
        rst=0;
        n=0;
        while ($fscanf(fd,"%d %d",expected,code)==2) begin
            for(i=0;i<364;i=i+1) begin
                wr=1;addr=i;
                if($fscanf(fd,"%d",data)!=1) $fatal(1,"Bad payload");
                @(negedge clk);
            end
            wr=0;start=1;
            @(negedge clk);start=0;cycles=0;
            while(done!==1 && cycles<12000) begin
                cycles=cycles+1; @(negedge clk);
            end
            if(done!==1 || score!==expected || action!==code[1:0])
                $fatal(1,"Frame %0d score %0d/%0d action %0d/%0d",n,score,expected,action,code);
            n=n+1;
        end
        if(n<1 || !$feof(fd)) $fatal(1,"Empty or broken test stream");
        $display("PASS LSTM: %0d signed results and actions, %0d cycles from start to done",n,cycles);
        $finish;
    end
endmodule
