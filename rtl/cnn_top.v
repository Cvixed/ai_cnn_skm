`timescale 1ns / 1ps

module cnn_top #(
    parameter integer IMG_WIDTH   = 4,
    parameter integer IMG_HEIGHT  = 4,
    parameter integer DATA_WIDTH  = 8,
    parameter integer ACC_WIDTH   = 24,
    parameter integer SHIFT_CONV1 = 7,
    parameter integer FC_IN_DIM   = 32,
    parameter integer NUM_CLASSES = 4
)(
    input  wire                        clk,
    input  wire                        rst_n,
    input  wire                        start,
    output reg                         done,
    input  wire signed [DATA_WIDTH-1:0] pixel_data,
    output reg                         axis_ready,
    output reg                         output_valid,
    output reg  [1:0]                  pred_class,
    output reg  signed [ACC_WIDTH-1:0] result
);

    localparam integer NUM_PIXELS = IMG_WIDTH * IMG_HEIGHT; // 16

    localparam [2:0] S_IDLE     = 3'd0,
                     S_LOAD_IMG = 3'd1,
                     S_START_CV = 3'd2,
                     S_WAIT_CV  = 3'd3,
                     S_START_FC = 3'd4,
                     S_WAIT_FC  = 3'd5,
                     S_FINISH   = 3'd6;

    reg [2:0] state, next_state;
    reg [4:0] pix_cnt; // 0..15

    reg  signed [(NUM_PIXELS*DATA_WIDTH)-1:0] img_flat;
    reg                                       conv_start;
    wire signed [(FC_IN_DIM*DATA_WIDTH)-1:0]  fmap_out;
    wire                                      fmap_valid;
    wire [4:0]                                fmap_addr;
    wire                                      conv_done;

    reg        fc_start;
    wire [1:0] fc_class;
    wire       fc_done;

    conv_layer_4x4 #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .SHIFT_CONV1(SHIFT_CONV1)
    ) u_conv_layer_4x4 (
        .clk(clk),
        .rst_n(rst_n),
        .start(conv_start),
        .img_flat(img_flat),
        .fmap_out(fmap_out),
        .fmap_valid(fmap_valid),
        .fmap_addr(fmap_addr),
        .done(conv_done)
    );

    fc_argmax #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH),
        .FC_IN_DIM(FC_IN_DIM),
        .NUM_CLASSES(NUM_CLASSES)
    ) u_fc_argmax (
        .clk(clk),
        .rst_n(rst_n),
        .start(fc_start),
        .fmap_flat(fmap_out),
        .pred_class(fc_class),
        .done(fc_done)
    );

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= S_IDLE;
        else
            state <= next_state;
    end

    always @(*) begin
        next_state = state;
        case (state)
            S_IDLE: begin
                if (start)
                    next_state = S_LOAD_IMG;
            end
            S_LOAD_IMG: begin
                if (pix_cnt == 5'd15)
                    next_state = S_START_CV;
            end
            S_START_CV: begin
                next_state = S_WAIT_CV;
            end
            S_WAIT_CV: begin
                if (conv_done)
                    next_state = S_START_FC;
            end
            S_START_FC: begin
                next_state = S_WAIT_FC;
            end
            S_WAIT_FC: begin
                if (fc_done)
                    next_state = S_FINISH;
            end
            S_FINISH: begin
                next_state = S_IDLE;
            end
            default: next_state = S_IDLE;
        endcase
    end

    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            pix_cnt      <= 5'd0;
            img_flat     <= {(NUM_PIXELS*DATA_WIDTH){1'b0}};
            conv_start   <= 1'b0;
            fc_start     <= 1'b0;
            axis_ready   <= 1'b0;
            output_valid <= 1'b0;
            pred_class   <= 2'd0;
            result       <= {ACC_WIDTH{1'b0}};
            done         <= 1'b0;
        end else begin
            conv_start   <= 1'b0;
            fc_start     <= 1'b0;
            axis_ready   <= 1'b0;
            output_valid <= 1'b0;
            done         <= 1'b0;

            case (state)
                S_IDLE: begin
                    pix_cnt <= 5'd0;
                    if (start) begin
                        axis_ready <= 1'b1;
                    end
                end

                S_LOAD_IMG: begin
                    axis_ready <= 1'b1;
                    img_flat[(pix_cnt*DATA_WIDTH) +: DATA_WIDTH] <= pixel_data;
                    if (pix_cnt < 5'd15) begin
                        pix_cnt <= pix_cnt + 5'd1;
                    end else begin
                        pix_cnt    <= 5'd0;
                        axis_ready <= 1'b0;
                    end
                end

                S_START_CV: begin
                    conv_start <= 1'b1;
                end

                S_WAIT_CV: begin
                    // Wait for conv_layer_4x4 to compute all 32 features
                end

                S_START_FC: begin
                    fc_start <= 1'b1;
                end

                S_WAIT_FC: begin
                    // Wait for fc_argmax to evaluate all 4 classes
                end

                S_FINISH: begin
                    pred_class   <= fc_class;
                    result       <= {{(ACC_WIDTH-2){1'b0}}, fc_class};
                    output_valid <= 1'b1;
                    done         <= 1'b1;
                end
            endcase
        end
    end

endmodule