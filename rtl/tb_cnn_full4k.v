`timescale 1ns / 1ps

// Full 4,000-Image RTL Accuracy & Bit-Exactness Testbench
// Run from project root:
//   iverilog -o sim4k.vvp rtl/cnn_top.v rtl/conv_layer_4x4.v rtl/conv3x3.v rtl/fc_argmax.v rtl/mac.v rtl/relu.v rtl/weights_rom.v rtl/tb_cnn_full4k.v
//   vvp sim4k.vvp
module tb_cnn_full4k;

    localparam integer CLK_PERIOD_NS = 20;
    localparam integer NUM_IMAGES    = 4000;
    localparam integer NUM_PIXELS    = 16;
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

    initial clk = 1'b0;
    always #(CLK_PERIOD_NS / 2) clk = ~clk;

    reg signed [7:0] all_imgs   [0:(NUM_IMAGES*NUM_PIXELS)-1];
    reg [7:0]        all_labels [0:NUM_IMAGES-1]; // [7:4]=true_label, [3:0]=golden_pred

    integer i, p, cyc_cnt;
    integer match_golden, correct_true, timeouts;
    integer cm [0:3][0:3];
    integer r, c;
    reg [1:0] true_lbl, gold_pred;

    initial begin
        $readmemh("exports/test_vectors/all_test_imgs.hex", all_imgs);
        $readmemh("exports/test_vectors/all_test_labels.hex", all_labels);

        match_golden = 0;
        correct_true = 0;
        timeouts     = 0;
        for (r = 0; r < 4; r = r + 1)
            for (c = 0; c < 4; c = c + 1)
                cm[r][c] = 0;

        rst_n      = 1'b0;
        start      = 1'b0;
        pixel_data = 8'sd0;
        repeat (4) @(posedge clk);
        @(negedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        $display("Running 4,000-image RTL simulation...");

        for (i = 0; i < NUM_IMAGES; i = i + 1) begin
            true_lbl  = all_labels[i][5:4];
            gold_pred = all_labels[i][1:0];

            @(negedge clk);
            start   = 1'b1;
            cyc_cnt = 0;
            @(posedge clk);
            cyc_cnt = cyc_cnt + 1;
            @(negedge clk);
            start = 1'b0;

            p = 0;
            while (p < NUM_PIXELS) begin
                if (axis_ready) begin
                    pixel_data = all_imgs[i*NUM_PIXELS + p];
                    @(posedge clk);
                    cyc_cnt = cyc_cnt + 1;
                    p = p + 1;
                    @(negedge clk);
                end else begin
                    @(posedge clk);
                    cyc_cnt = cyc_cnt + 1;
                    @(negedge clk);
                end
            end
            pixel_data = 8'sd0;

            while (!done && (cyc_cnt < TIMEOUT_CYC)) begin
                @(posedge clk);
                cyc_cnt = cyc_cnt + 1;
                @(negedge clk);
            end

            if (!done) begin
                timeouts = timeouts + 1;
            end else begin
                if (pred_class === gold_pred)
                    match_golden = match_golden + 1;
                if (pred_class === true_lbl)
                    correct_true = correct_true + 1;
                cm[true_lbl][pred_class] = cm[true_lbl][pred_class] + 1;
            end

            if ((i + 1) % 400 == 0) begin
                $display(
                    "[RTL %04d/%04d] golden_match=%0d/%0d (%0.2f%%) | rtl_acc=%0.2f%% (%0d/%0d) | timeouts=%0d | latency=%0d cyc",
                    i + 1, NUM_IMAGES,
                    match_golden, i + 1, (match_golden * 100.0) / (i + 1),
                    (correct_true * 100.0) / (i + 1), correct_true, i + 1,
                    timeouts, cyc_cnt
                );
            end
        end

        $display("======================================================================");
        $display("  FULL 4,000-IMAGE RTL SIMULATION RESULTS                             ");
        $display("======================================================================");
        $display("  Timeouts                  : %0d", timeouts);
        $display("  RTL vs Golden Agreement   : %0d / %0d (%0.2f%%)",
                 match_golden, NUM_IMAGES, (match_golden * 100.0) / NUM_IMAGES);
        $display("  RTL vs True Label Accuracy: %0d / %0d (%0.2f%%)",
                 correct_true, NUM_IMAGES, (correct_true * 100.0) / NUM_IMAGES);
        $display("");
        $display("  RTL Confusion Matrix (rows = Actual, cols = Predicted):");
        $display("  Actual\\Pred     Cat     Dog    Deer   Horse");
        $display("  Cat         %7d %7d %7d %7d", cm[0][0], cm[0][1], cm[0][2], cm[0][3]);
        $display("  Dog         %7d %7d %7d %7d", cm[1][0], cm[1][1], cm[1][2], cm[1][3]);
        $display("  Deer        %7d %7d %7d %7d", cm[2][0], cm[2][1], cm[2][2], cm[2][3]);
        $display("  Horse       %7d %7d %7d %7d", cm[3][0], cm[3][1], cm[3][2], cm[3][3]);
        $display("======================================================================");
        $finish;
    end

endmodule
