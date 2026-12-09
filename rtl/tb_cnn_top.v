`timescale 1ns / 1ps

// Pure Verilog-2005 Testbench for rtl/cnn_top.v (4x4 Grayscale cnn_pad0)
// Behavioral RTL simulation (from project root):
//   iverilog -o sim.vvp rtl/cnn_top.v rtl/conv_layer_4x4.v rtl/conv3x3.v rtl/fc_argmax.v rtl/mac.v rtl/relu.v rtl/weights_rom.v rtl/tb_cnn_top.v
//   vvp sim.vvp
// Gate-Level Simulation (add -DGLS so internal hierarchy probes are skipped):
//   iverilog -DFUNCTIONAL -DSIM -DGLS -o gls.vvp ... final/nl/cnn_top.nl.v rtl/tb_cnn_top.v
module tb_cnn_top;

    localparam integer CLK_PERIOD_NS = 20; // 50 MHz reference clock
    localparam integer NUM_IMAGES    = 20;
    localparam integer NUM_PIXELS    = 16;
    localparam integer CONV1_LEN     = 32;
    localparam integer TIMEOUT_CYC   = 5000;

    reg                 clk;
    reg                 rst_n;
    reg                 start;
    reg  signed [7:0]   pixel_data;

    wire                done;
    wire                axis_ready;
    wire                output_valid;
    wire [1:0]          pred_class;
    wire signed [23:0]  result;

    cnn_top #(
        .IMG_WIDTH(4),
        .IMG_HEIGHT(4),
        .DATA_WIDTH(8),
        .ACC_WIDTH(24),
        .SHIFT_CONV1(7),
        .FC_IN_DIM(32),
        .NUM_CLASSES(4)
    ) dut (
        .clk(clk),
        .rst_n(rst_n),
        .start(start),
        .done(done),
        .pixel_data(pixel_data),
        .axis_ready(axis_ready),
        .output_valid(output_valid),
        .pred_class(pred_class),
        .result(result)
    );

    // Clock generator
    initial clk = 1'b0;
    always #(CLK_PERIOD_NS / 2) clk = ~clk;

    // Test vector storage
    reg [99:0]        golden_mem [0:NUM_IMAGES-1];
    reg signed [7:0]  img_mem    [0:NUM_PIXELS-1];
    reg signed [7:0]  conv1_exp  [0:CONV1_LEN-1];

    reg [8*80-1:0]    img_path;
    reg [8*80-1:0]    conv1_path;

    integer           img_idx;
    integer           pix_idx;
    integer           cyc_cnt;
    integer           total_cycles;
    integer           min_cycles;
    integer           max_cycles;
    integer           pass_cnt;
    integer           fail_cnt;
    integer           conv1_mismatches;
    integer           k;

    reg [1:0]         exp_class;
    reg signed [7:0]  rtl_c1_val;

    initial begin
        $dumpfile("tb_cnn_top.vcd");
        $dumpvars(0, tb_cnn_top);

        $readmemh("exports/test_vectors/golden_out.hex", golden_mem);

        pass_cnt     = 0;
        fail_cnt     = 0;
        total_cycles = 0;
        min_cycles   = 999999;
        max_cycles   = 0;

        rst_n      = 1'b0;
        start      = 1'b0;
        pixel_data = 8'sd0;
        repeat (4) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        $display("======================================================================");
        $display("  RTL Testbench: cnn_top (4x4 Grayscale cnn_pad0, 20 Test Vectors)    ");
        $display("======================================================================");

        for (img_idx = 0; img_idx < NUM_IMAGES; img_idx = img_idx + 1) begin
            $sformat(img_path,   "exports/test_vectors/test_img_%02d.hex", img_idx);
            $sformat(conv1_path, "exports/test_vectors/layer_dumps/img_%02d_conv1.hex", img_idx);
            $readmemh(img_path, img_mem);
            $readmemh(conv1_path, conv1_exp);

            exp_class = golden_mem[img_idx][97:96];

            // Pulse start for 1 cycle on negedge so setup time is clean
            @(negedge clk);
            start   = 1'b1;
            cyc_cnt = 0;
            @(posedge clk);
            cyc_cnt = cyc_cnt + 1;

            @(negedge clk);
            start = 1'b0;

            // Stream 16 INT8 pixels while axis_ready is asserted
            pix_idx = 0;
            while (pix_idx < NUM_PIXELS) begin
                if (axis_ready) begin
                    pixel_data = img_mem[pix_idx];
                    @(posedge clk);
                    cyc_cnt = cyc_cnt + 1;
                    pix_idx = pix_idx + 1;
                    @(negedge clk);
                end else begin
                    @(posedge clk);
                    cyc_cnt = cyc_cnt + 1;
                    @(negedge clk);
                end
            end
            pixel_data = 8'sd0;

            // Wait for inference completion
            while (!done && (cyc_cnt < TIMEOUT_CYC)) begin
                @(posedge clk);
                cyc_cnt = cyc_cnt + 1;
                @(negedge clk);
            end

            if (!done) begin
                $display("[FAIL] img_%02d | TIMEOUT after %0d cycles", img_idx, cyc_cnt);
                fail_cnt = fail_cnt + 1;
            end else begin
                // Check intermediate Conv1 feature map (32 values) in behavioral RTL sim
                conv1_mismatches = 0;
`ifndef GLS
                for (k = 0; k < CONV1_LEN; k = k + 1) begin
                    rtl_c1_val = dut.u_conv_layer_4x4.fmap_out[(k*8) +: 8];
                    if (rtl_c1_val !== conv1_exp[k])
                        conv1_mismatches = conv1_mismatches + 1;
                end
`endif

                total_cycles = total_cycles + cyc_cnt;
                if (cyc_cnt < min_cycles) min_cycles = cyc_cnt;
                if (cyc_cnt > max_cycles) max_cycles = cyc_cnt;

                if ((pred_class === exp_class) && (conv1_mismatches == 0)) begin
                    $display(
                        "[PASS] img_%02d | pred=%0d exp=%0d | conv1_err=0 | latency=%0d cycles (%0d ns)",
                        img_idx, pred_class, exp_class, cyc_cnt, cyc_cnt * CLK_PERIOD_NS
                    );
                    pass_cnt = pass_cnt + 1;
                end else begin
                    $display(
                        "[FAIL] img_%02d | pred=%0d exp=%0d | conv1_mismatches=%0d/32 | latency=%0d cycles",
                        img_idx, pred_class, exp_class, conv1_mismatches, cyc_cnt
                    );
                    fail_cnt = fail_cnt + 1;
                end
            end

            // Wait 2 idle cycles before next image
            repeat (2) @(posedge clk);
        end

        $display("======================================================================");
        $display("  SUMMARY: PASS=%0d/%0d | FAIL=%0d/%0d", pass_cnt, NUM_IMAGES, fail_cnt, NUM_IMAGES);
        if ((pass_cnt + fail_cnt) > 0) begin
            $display(
                "  LATENCY: avg=%0d cycles | min=%0d | max=%0d (@ %0d ns clk)",
                total_cycles / (pass_cnt + fail_cnt), min_cycles, max_cycles, CLK_PERIOD_NS
            );
        end
        $display("======================================================================");

        if (fail_cnt == 0)
            $display("ALL RTL CHECKS PASSED BIT-EXACT!");
        else
            $display("SOME RTL CHECKS FAILED - inspect conv1_mismatches or waveform tb_cnn_top.vcd");

        $finish;
    end

endmodule
