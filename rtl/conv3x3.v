`timescale 1ns / 1ps

module conv3x3_serial #(
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 24
)(
    input  wire clk,
    input  wire rst_n,
    input  wire start,

    input  wire signed [DATA_WIDTH-1:0] a0,a1,a2,
    input  wire signed [DATA_WIDTH-1:0] a3,a4,a5,
    input  wire signed [DATA_WIDTH-1:0] a6,a7,a8,

    input  wire signed [DATA_WIDTH-1:0] w0,w1,w2,
    input  wire signed [DATA_WIDTH-1:0] w3,w4,w5,
    input  wire signed [DATA_WIDTH-1:0] w6,w7,w8,

    output reg  signed [ACC_WIDTH-1:0] result,
    output reg  done
);

    // Reduced 3-state FSM
    localparam IDLE = 2'd0,
               RUN  = 2'd1,
               DONE = 2'd2;

    reg [1:0] state, next_state;
    reg [3:0] idx;

    // MAC control
    reg clear;
    reg compute;
    reg signed [DATA_WIDTH-1:0] a_sel, b_sel;
    wire signed [ACC_WIDTH-1:0] acc;

    mac_simple #(
        .DATA_WIDTH(DATA_WIDTH),
        .ACC_WIDTH(ACC_WIDTH)
    ) mac_u (
        .clk(clk),
        .clear(clear),
        .compute(compute),
        .a(a_sel),
        .b(b_sel),
        .acc(acc)
    );

    // State register
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n)
            state <= IDLE;
        else
            state <= next_state;
    end

    // Next-state logic
    always @(*) begin
        next_state = state;
        case (state)
            IDLE : if (start) next_state = RUN;
            RUN  : if (idx == 4'd8) next_state = DONE;
            DONE : next_state = IDLE;
            default : next_state = IDLE;
        endcase
    end

    // Counter and control signals
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            idx     <= 4'd0;
            clear   <= 1'b0;
            compute <= 1'b0;
            done    <= 1'b0;
            result  <= {ACC_WIDTH{1'b0}};
        end else begin
            clear   <= 1'b0;
            compute <= 1'b0;
            done    <= 1'b0;

            case (state)
                IDLE: begin
                    idx <= 4'd0;
                    if (start)
                        clear <= 1'b1; // Zero out acc on the cycle we enter RUN
                end

                RUN: begin
                    compute <= 1'b1;
                    if (idx < 4'd8)
                        idx <= idx + 4'd1;
                end

                DONE: begin
                    result <= acc; // Captures acc after the idx == 8 MAC finishes
                    done   <= 1'b1;
                end
            endcase
        end
    end

    // Select current (a, w) pair based on idx (0..8)
    always @(*) begin
        case (idx)
            4'd0:    begin a_sel = a0; b_sel = w0; end
            4'd1:    begin a_sel = a1; b_sel = w1; end
            4'd2:    begin a_sel = a2; b_sel = w2; end
            4'd3:    begin a_sel = a3; b_sel = w3; end
            4'd4:    begin a_sel = a4; b_sel = w4; end
            4'd5:    begin a_sel = a5; b_sel = w5; end
            4'd6:    begin a_sel = a6; b_sel = w6; end
            4'd7:    begin a_sel = a7; b_sel = w7; end
            4'd8:    begin a_sel = a8; b_sel = w8; end
            default: begin a_sel = {DATA_WIDTH{1'b0}}; b_sel = {DATA_WIDTH{1'b0}}; end
        endcase
    end

endmodule