`timescale 1ns / 1ps

module fc_argmax #(
    parameter integer DATA_WIDTH  = 8,
    parameter integer ACC_WIDTH   = 24,
    parameter integer FC_IN_DIM   = 32, // 2x2x8 = 32 features
    parameter integer NUM_CLASSES = 4   // 0..3
)(
    input  wire                                       clk,
    input  wire                                       rst_n,
    input  wire                                       start,

    // 32 signed INT8 features from conv_layer_4x4: index ic (0..31) at [ic*8 +: 8]
    input  wire signed [(FC_IN_DIM*DATA_WIDTH)-1:0]   fmap_flat,

    output reg  [1:0]                                 pred_class,
    output reg                                        done
);

    // 4-state FSM for computing 4 class scores and picking ArgMax
    localparam S_IDLE     = 2'd0,
               S_ACCUM    = 2'd1,
               S_ADD_BIAS = 2'd2,
               S_DONE     = 2'd3;

    reg [1:0] state, next_state;
    reg [1:0] oc;           // Current class index: 0..3
    reg [4:0] ic;           // Current feature index: 0..31

    // Running dot-product accumulator and ArgMax tracking registers
    reg signed [ACC_WIDTH-1:0] acc;
    reg signed [ACC_WIDTH-1:0] best_score;
    reg [1:0]                  best_class;

    // ROM address and data signals
    wire [6:0]                  w_addr;
    wire signed [DATA_WIDTH-1:0] w_data;
    wire signed [ACC_WIDTH-1:0]  b_data;

    assign w_addr = ({5'b00000, oc} * 7'd32) + {2'b00, ic};

    fc1_weights_rom u_fc1_w_rom (
        .addr(w_addr),
        .data(w_data)
    );

    fc1_biases_rom u_fc1_b_rom (
        .addr(oc),
        .data(b_data)
    );

    // Extract current signed feature x[ic] and compute x[ic] * w[oc, ic]
    wire signed [DATA_WIDTH-1:0] x_val;
    wire signed [(2*DATA_WIDTH)-1:0] prod;
    wire signed [ACC_WIDTH-1:0]  prod_ext;
    wire signed [ACC_WIDTH-1:0]  biased_score;

    assign x_val        = fmap_flat[(ic*DATA_WIDTH) +: DATA_WIDTH];
    assign prod         = x_val * w_data;
    assign prod_ext     = {{(ACC_WIDTH-(2*DATA_WIDTH)){prod[(2*DATA_WIDTH)-1]}}, prod};
    assign biased_score = acc + b_data;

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
                    next_state = S_ACCUM;
            end
            S_ACCUM: begin
                if (ic == 5'd31)
                    next_state = S_ADD_BIAS;
            end
            S_ADD_BIAS: begin
                next_state = S_DONE;
            end
            S_DONE: begin
                if (oc == 2'd3)
                    next_state = S_IDLE;
                else
                    next_state = S_ACCUM;
            end
            default: next_state = S_IDLE;
        endcase
    end

    // Sequential datapath: 32-term MAC, bias add, and ArgMax comparison
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            oc         <= 2'd0;
            ic         <= 5'd0;
            acc        <= {ACC_WIDTH{1'b0}};
            best_score <= {1'b1, {(ACC_WIDTH-1){1'b0}}}; // Most negative signed INT24
            best_class <= 2'd0;
            pred_class <= 2'd0;
            done       <= 1'b0;
        end else begin
            done <= 1'b0;

            case (state)
                S_IDLE: begin
                    oc         <= 2'd0;
                    ic         <= 5'd0;
                    acc        <= {ACC_WIDTH{1'b0}};
                    best_score <= {1'b1, {(ACC_WIDTH-1){1'b0}}};
                    best_class <= 2'd0;
                end

                S_ACCUM: begin
                    acc <= acc + prod_ext;
                    if (ic < 5'd31) begin
                        ic <= ic + 5'd1;
                    end else begin
                        ic <= 5'd0;
                    end
                end

                S_ADD_BIAS: begin
                    // On first class (oc == 0), initialize best_score/best_class;
                    // for oc > 0, update winner only if current score is strictly greater.
                    if (oc == 2'd0) begin
                        best_score <= biased_score;
                        best_class <= 2'd0;
                    end else if (biased_score > best_score) begin
                        best_score <= biased_score;
                        best_class <= oc;
                    end
                end

                S_DONE: begin
                    acc <= {ACC_WIDTH{1'b0}};
                    if (oc == 2'd3) begin
                        pred_class <= (best_class);
                        done       <= 1'b1;
                        oc         <= 2'd0;
                    end else begin
                        oc <= oc + 2'd1;
                    end
                end
            endcase
        end
    end

endmodule