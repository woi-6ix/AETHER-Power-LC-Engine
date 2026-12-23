`timescale 1ns/1ps
module hybrid_tb;
    reg clk=0, rst=1, wr=0, start=0, extended=1;
    reg [9:0] addr;
    reg [15:0] data;
    wire done, invalid;
    wire signed [39:0] score;
    wire [1:0] action;
    integer fd, i, n, code, cycles, lc, posterior, hmm, n_pair, slow_pair, slow_all;
    reg signed [39:0] expected;
    always #5 clk=~clk;
    hybrid_core dut(.*);
    initial begin
        fd=$fopen("build/hybrid.txt","r");
        if (!fd) $fatal(1,"Missing vectors");
        repeat(2) @(negedge clk);
        rst=0;
        n=0; n_pair=0; slow_pair=0; slow_all=0;
        while ($fscanf(fd,"%d %d %d %d %d",expected,code,lc,posterior,hmm)==5) begin
            for (i=0;i<956;i=i+1) begin
                wr=1; addr=i;
                if ($fscanf(fd,"%d",data)!=1) $fatal(1,"Bad payload");
                @(negedge clk);
            end
            if (invalid!==0) $fatal(1,"Rejected valid frame %0d",n);
            wr=0; start=1;
            @(negedge clk); start=0; cycles=0;
            while (done!==1 && cycles<12000) begin
                cycles=cycles+1; @(negedge clk);
            end
            if (dut.labels[3]!==lc[15:0] || dut.p!==posterior[14:0] || dut.hmm!==hmm)
                $fatal(1,"Frame %0d LC %0d/%0d high %0d/%0d spread %0d/%0d",
                        n,dut.labels[3],lc,dut.p,posterior,dut.hmm,hmm);
            if (done!==1 || score!==expected || action!==code[1:0])
                $fatal(1,"Frame %0d score %0d/%0d action %0d/%0d",n,score,expected,action,code);
            if (dut.pair_only) begin
                n_pair=n_pair+1;
                if (cycles>slow_pair) slow_pair=cycles;
            end else if (cycles>slow_all) slow_all=cycles;
            n=n+1;
        end
        if (n_pair<1 || n_pair==n || !$feof(fd)) $fatal(1,"Empty or broken test stream");
        $display("PASS LC + HMM %0d, with LSTM %0d, max clocks %0d / %0d",n_pair,n-n_pair,slow_pair,slow_all);
        $finish;
    end
endmodule
