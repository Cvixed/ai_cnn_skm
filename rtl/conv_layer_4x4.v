`timescale 1ns / 1ps

module conv_layer_4x4 #(
    parameter integer DATA_WIDTH  = 8,
    parameter integer ACC_WIDTH   = 24,
    parameter integer SHIFT_CONV1 = 7
)(
    input  wire                                       clk,
    input  wire                                       rst_n,
    input  wire                                       start,

    // 16 signed INT8 pixels in row-major order: pixel r*4 + c (0..15)
    input  wire signed [(16*DATA_WIDTH)-1:0]          img_flat,

    // Flattened 2x2x8 (32 entries) outputs clamped to [0, 127] (8-bit signed [7:0])
    output reg  signed [(32*DATA_WIDTH)-1:0]          fmap_out,
    output reg                                        fmap_valid,
    output reg  [4:0]                                 fmap_addr,
    output reg                                        done
);

    // FSM states
    localparam S_IDLE     = 3'd0,
               S_LOAD_W   = 3'd1,
               S_START    = 3'd2,
               S_WAIT_MAC = 3'd3,
               S_STORE    = 3'd4;

    reg [2:0] state, next_state;
    reg [2:0] oc;       // Filter index 0..7
    reg [1:0] win_idx;  // Window index 0..3 -> (0,0), (0,1), (1,0), (1,1)
    reg [3:0] w_idx;    // Kernel element index 0..8 when loading w0..w8

    // Unpack 4x4 image into 16 individual signed pixels: p0..p15
    wire signed [DATA_WIDTH-1:0] p0  = img_flat[(0*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p1  = img_flat[(1*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p2  = img_flat[(2*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p3  = img_flat[(3*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p4  = img_flat[(4*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p5  = img_flat[(5*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p6  = img_flat[(6*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p7  = img_flat[(7*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p8  = img_flat[(8*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p9  = img_flat[(9*DATA_WIDTH)  +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p10 = img_flat[(10*DATA_WIDTH) +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p11 = img_flat[(11*DATA_WIDTH) +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p12 = img_flat[(12*DATA_WIDTH) +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p13 = img_flat[(13*DATA_WIDTH) +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p14 = img_flat[(14*DATA_WIDTH) +: DATA_WIDTH];
    wire signed [DATA_WIDTH-1:0] p15 = img_flat[(15*DATA_WIDTH) +: DATA_WIDTH];

    // Select 9 pixels (a0..a8) for the active 3x3 window (win_idx = 0..3)
    reg signed [DATA_WIDTH-1:0] a0, a1, a2;
    reg signed [DATA_WIDTH-1:0] a3, a4, a5;
    reg signed [DATA_WIDTH-1:0] a6, a7, a8;

    always @(*) begin
        a0 = p0; a1 = p1; a2 = p2;
        a3 = p4; a4 = p5; a5 = p6;
        a6 = p8; a7 = p9; a8 = p10;
        case (win_idx)
            2'd0: begin // top-left 3x3: rows 0..2, cols 0..2
                a0 = p0;  a1 = p1;  a2 = p2;
                a3 = p4;  a4 = p5;  a5 = p6;
                a6 = p8;  a7 = p9;  a8 = p10;
            end
            2'd1: begin // top-right 3x3: rows 0..2, cols 1..3
                a0 = p1;  a1 = p2;  a2 = p3;
                a3 = p5;  a4 = p6;  a5 = p7;
                a6 = p9;  a7 = p10; a8 = p11;
            end
            2'd2: begin // bottom-left 3x3: rows 1..3, cols 0..2
                a0 = p4;  a1 = p5;  a2 = p6;
                a3 = p8;  a4 = p9;  a5 = p10;
                a6 = p12; a7 = p13; a8 = p14;
            end
            2'd3: begin // bottom-right 3x3: rows 1..3, cols 1..3
                a0 = p5;  a1 = p6;  a2 = p7;
                a3 = p9;  a4 = p10; a5 = p11;
                a6 = p13; a7 = p14; a8 = p15;
            end
        endcase
    end

    // ROM lookups for Conv1 weights (0..71) and Conv1 biases (0..7)
    wire [6:0]                   w_rom_addr;
    wire signed [DATA_WIDTH-1:0] w_rom_data;
    wire signed [ACC_WIDTH-1:0]  bias_data;

    assign w_rom_addr = ({4'b0000, oc} * 7'd9) + {3'b000, w_idx};

    conv1_weights_rom u_conv1_w_rom (
        .addr(w_rom_addr),
        .data(w_rom_data)
    );

    conv1_biases_rom u_conv1_b_rom (
        .addr(oc),
        .data(bias_data)
    );

    // Latched 9 weights (w0..w8) for current filter oc
    reg signed [DATA_WIDTH-1:0] w0, w1, w2;
    reg signed [DATA_WIDTH-1:0] w3, w4, w5;
    reg signed [DATA_WIDTH-1:0] w6, w7, w8;

    // Serial 3x3 convolution engine
    reg                         conv_start;
    wire signed [ACC_WIDTH-1:0] conv_result;
    wire                        conv_done;

    conv3x3_serial #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) u_conv3x3 (
        .clk(clk),
        .rst_n(rst_n),
        .start(conv_start),
        .a0(a0), .a1(a1), .a2(a2),
        .a3(a3), .a4(a4), .a5(a5),
        .a6(a6), .a7(a7), .a8(a8),
        .w0(w0), .w1(w1), .w2(w2),
        .w3(w3), .w4(w4), .w5(w5),
        .w6(w6), .w7(w7), .w8(w8),
        .result(conv_result),
        .done(conv_done)
    );

    // Add Conv1 bias (INT24) -> ReLU -> arithmetic shift right by SHIFT_CONV1 (7)
    wire signed [ACC_WIDTH-1:0]  biased_sum;
    wire signed [ACC_WIDTH-1:0]  relu_out;
    wire signed [ACC_WIDTH-1:0]  shifted_out;
    reg  signed [DATA_WIDTH-1:0] clamped_out;

    assign biased_sum  = conv_result + bias_data;
    assign shifted_out = relu_out >>> SHIFT_CONV1;

    relu #(
        .WIDTH(ACC_WIDTH)
    ) u_relu (
        .din(biased_sum),
        .dout(relu_out)
    );

    // Clamp post-shift value to [0, 127] (signed 8-bit 8'sd0 .. 8'sd127)
    always @(*) begin
        if (shifted_out <= {{(ACC_WIDTH-1){1'b0}}, 1'b0})
            clamped_out = 8'sd0;
        else if (shifted_out > 24'sd127)
            clamped_out = 8'sd127;
        else
            clamped_out = shifted_out[DATA_WIDTH-1:0];
    end

    // State register
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= S_IDLE;
        else
            state <= next_state;
    end

    // Next-state logic
    always @(*) begin
        next_state = state;
        case (state)
            S_IDLE: begin
                if (start)
                    next_state = S_LOAD_W;
            end
            S_LOAD_W: begin
                if (w_idx == 4'd8)
                    next_state = S_START;
            end
            S_START: begin
                next_state = S_WAIT_MAC;
            end
            S_WAIT_MAC: begin
                if (conv_done)
                    next_state = S_STORE;
            end
            S_STORE: begin
                if ((oc == 3'd7) && (win_idx == 2'd3))
                    next_state = S_IDLE;
                else if (win_idx == 2'd3)
                    next_state = S_LOAD_W;
                else
                    next_state = S_START;
            end
            default: next_state = S_IDLE;
        endcase
    end

    // Output feature index: 0..31 (oc * 4 + win_idx)
    wire [4:0] out_index;
    assign out_index = {2'b00, oc} * 5'd4 + {3'b000, win_idx};

    // Sequential control, weight capture, and feature storage
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            oc         <= 3'd0;
            win_idx    <= 2'd0;
            w_idx      <= 4'd0;
            w0 <= 8'sd0; w1 <= 8'sd0; w2 <= 8'sd0;
            w3 <= 8'sd0; w4 <= 8'sd0; w5 <= 8'sd0;
            w6 <= 8'sd0; w7 <= 8'sd0; w8 <= 8'sd0;
            conv_start <= 1'b0;
            fmap_out   <= {(32*DATA_WIDTH){1'b0}};
            fmap_valid <= 1'b0;
            fmap_addr  <= 5'd0;
            done       <= 1'b0;
        end else begin
            conv_start <= 1'b0;
            fmap_valid <= 1'b0;
            done       <= 1'b0;

            case (state)
                S_IDLE: begin
                    oc      <= 3'd0;
                    win_idx <= 2'd0;
                    w_idx   <= 4'd0;
                end

                S_LOAD_W: begin
                    case (w_idx)
                        4'd0: w0 <= w_rom_data;
                        4'd1: w1 <= w_rom_data;
                        4'd2: w2 <= w_rom_data;
                        4'd3: w3 <= w_rom_data;
                        4'd4: w4 <= w_rom_data;
                        4'd5: w5 <= w_rom_data;
                        4'd6: w6 <= w_rom_data;
                        4'd7: w7 <= w_rom_data;
                        4'd8: w8 <= w_rom_data;
                        default: ;
                    endcase

                    if (w_idx < 4'd8)
                        w_idx <= w_idx + 4'd1;
                    else
                        w_idx <= 4'd0;
                end

                S_START: begin
                    conv_start <= 1'b1;
                end

                S_WAIT_MAC: begin
                    // Wait for conv3x3_serial to complete its 9-cycle MAC pass
                end

                S_STORE: begin
                    fmap_out[(out_index*DATA_WIDTH) +: DATA_WIDTH] <= clamped_out;
                    fmap_addr  <= out_index;
                    fmap_valid <= 1'b1;

                    if ((oc == 3'd7) && (win_idx == 2'd3)) begin
                        done <= 1'b1;
                    end else if (win_idx == 2'd3) begin
                        win_idx <= 2'd0;
                        oc      <= oc + 3'd1;
                        w_idx   <= 4'd0;
                    end else begin
                        win_idx <= win_idx + 2'd1;
                    end
                end
            endcase
        end
    end

endmodule