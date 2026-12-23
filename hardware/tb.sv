`timescale 1ns/1ps
module tb;
    reg clk = 0, rst = 1, in_valid = 0, first = 0, last = 0;
    reg signed [17:0] x_in, w_in;
    reg signed [47:0] gate;
    wire out_valid;
    wire signed [47:0] score;
    wire [1:0] action;
    reg signed [17:0] xs[0:12], ws[0:12];
    reg signed [47:0] wanted;
    integer code, i, n, fd, ok;
    string filename;
    always #5 clk = ~clk;
    ridge_mac dut(.*);
    initial begin
        if (!$value$plusargs("vectors=%s",filename)) filename = "results/vectors.txt";
        fd = $fopen(filename,"r");
        if (fd == 0) $fatal(1,"Cannot open vector file");
        n = 0;
        repeat (2) @(negedge clk);
        if (out_valid !== 0 || score !== 0 || action !== 0) $fatal(1,"Reset failure");
        rst = 0;
        ok = $fscanf(fd,"%d",xs[0]);
        while (ok == 1) begin
            for (i=1; i<13; i=i+1) if ($fscanf(fd,"%d",xs[i]) != 1) $fatal(1,"Bad X");
            for (i=0; i<13; i=i+1) if ($fscanf(fd,"%d",ws[i]) != 1) $fatal(1,"Bad W");
            if ($fscanf(fd,"%d %d %d",gate,wanted,code) != 3) $fatal(1,"Bad target");
            for (i=0; i<13; i=i+1) begin
                if (i==5 && n%3==0) begin
                    in_valid=0; first=1; last=1;
                    @(negedge clk);
                    if (out_valid !== 0) $fatal(1,"Output on stalled input");
                end
                in_valid=1; first=(i==0); last=(i==12);
                x_in=xs[i]; w_in=ws[i];
                @(negedge clk);
                if (out_valid !== (i==12)) $fatal(1,"Invalid timing at vector %0d",n);
            end
            if (score !== wanted || action !== code[1:0])
                $fatal(1,"Mismatch %0d: score %0d vs %0d, action %0d vs %0d",n,score,wanted,action,code);
            n=n+1;
            ok=$fscanf(fd,"%d",xs[0]);
        end
        if (!$feof(fd) || n==0) $fatal(1,"Empty or malformed vector file");
        in_valid = 0;
        @(negedge clk);
        if (out_valid !== 0) $fatal(1,"Unexpected trailing valid");
        $display("PASS: %0d vectors matched Python integer scores and decisions",n);
        $fclose(fd);
        $finish;
    end
endmodule
