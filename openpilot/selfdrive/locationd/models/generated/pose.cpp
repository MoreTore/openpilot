#include "pose.h"

namespace {
#define DIM 18
#define EDIM 18
#define MEDIM 18
typedef void (*Hfun)(double *, double *, double *);
const static double MAHA_THRESH_4 = 7.814727903251177;
const static double MAHA_THRESH_10 = 7.814727903251177;
const static double MAHA_THRESH_13 = 7.814727903251177;
const static double MAHA_THRESH_14 = 7.814727903251177;

/******************************************************************************
 *                      Code generated with SymPy 1.14.0                      *
 *                                                                            *
 *              See http://www.sympy.org/ for more information.               *
 *                                                                            *
 *                         This file is part of 'ekf'                         *
 ******************************************************************************/
void err_fun(double *nom_x, double *delta_x, double *out_2169963347835767248) {
   out_2169963347835767248[0] = delta_x[0] + nom_x[0];
   out_2169963347835767248[1] = delta_x[1] + nom_x[1];
   out_2169963347835767248[2] = delta_x[2] + nom_x[2];
   out_2169963347835767248[3] = delta_x[3] + nom_x[3];
   out_2169963347835767248[4] = delta_x[4] + nom_x[4];
   out_2169963347835767248[5] = delta_x[5] + nom_x[5];
   out_2169963347835767248[6] = delta_x[6] + nom_x[6];
   out_2169963347835767248[7] = delta_x[7] + nom_x[7];
   out_2169963347835767248[8] = delta_x[8] + nom_x[8];
   out_2169963347835767248[9] = delta_x[9] + nom_x[9];
   out_2169963347835767248[10] = delta_x[10] + nom_x[10];
   out_2169963347835767248[11] = delta_x[11] + nom_x[11];
   out_2169963347835767248[12] = delta_x[12] + nom_x[12];
   out_2169963347835767248[13] = delta_x[13] + nom_x[13];
   out_2169963347835767248[14] = delta_x[14] + nom_x[14];
   out_2169963347835767248[15] = delta_x[15] + nom_x[15];
   out_2169963347835767248[16] = delta_x[16] + nom_x[16];
   out_2169963347835767248[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_8717741372568958082) {
   out_8717741372568958082[0] = -nom_x[0] + true_x[0];
   out_8717741372568958082[1] = -nom_x[1] + true_x[1];
   out_8717741372568958082[2] = -nom_x[2] + true_x[2];
   out_8717741372568958082[3] = -nom_x[3] + true_x[3];
   out_8717741372568958082[4] = -nom_x[4] + true_x[4];
   out_8717741372568958082[5] = -nom_x[5] + true_x[5];
   out_8717741372568958082[6] = -nom_x[6] + true_x[6];
   out_8717741372568958082[7] = -nom_x[7] + true_x[7];
   out_8717741372568958082[8] = -nom_x[8] + true_x[8];
   out_8717741372568958082[9] = -nom_x[9] + true_x[9];
   out_8717741372568958082[10] = -nom_x[10] + true_x[10];
   out_8717741372568958082[11] = -nom_x[11] + true_x[11];
   out_8717741372568958082[12] = -nom_x[12] + true_x[12];
   out_8717741372568958082[13] = -nom_x[13] + true_x[13];
   out_8717741372568958082[14] = -nom_x[14] + true_x[14];
   out_8717741372568958082[15] = -nom_x[15] + true_x[15];
   out_8717741372568958082[16] = -nom_x[16] + true_x[16];
   out_8717741372568958082[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_4552675984873656925) {
   out_4552675984873656925[0] = 1.0;
   out_4552675984873656925[1] = 0.0;
   out_4552675984873656925[2] = 0.0;
   out_4552675984873656925[3] = 0.0;
   out_4552675984873656925[4] = 0.0;
   out_4552675984873656925[5] = 0.0;
   out_4552675984873656925[6] = 0.0;
   out_4552675984873656925[7] = 0.0;
   out_4552675984873656925[8] = 0.0;
   out_4552675984873656925[9] = 0.0;
   out_4552675984873656925[10] = 0.0;
   out_4552675984873656925[11] = 0.0;
   out_4552675984873656925[12] = 0.0;
   out_4552675984873656925[13] = 0.0;
   out_4552675984873656925[14] = 0.0;
   out_4552675984873656925[15] = 0.0;
   out_4552675984873656925[16] = 0.0;
   out_4552675984873656925[17] = 0.0;
   out_4552675984873656925[18] = 0.0;
   out_4552675984873656925[19] = 1.0;
   out_4552675984873656925[20] = 0.0;
   out_4552675984873656925[21] = 0.0;
   out_4552675984873656925[22] = 0.0;
   out_4552675984873656925[23] = 0.0;
   out_4552675984873656925[24] = 0.0;
   out_4552675984873656925[25] = 0.0;
   out_4552675984873656925[26] = 0.0;
   out_4552675984873656925[27] = 0.0;
   out_4552675984873656925[28] = 0.0;
   out_4552675984873656925[29] = 0.0;
   out_4552675984873656925[30] = 0.0;
   out_4552675984873656925[31] = 0.0;
   out_4552675984873656925[32] = 0.0;
   out_4552675984873656925[33] = 0.0;
   out_4552675984873656925[34] = 0.0;
   out_4552675984873656925[35] = 0.0;
   out_4552675984873656925[36] = 0.0;
   out_4552675984873656925[37] = 0.0;
   out_4552675984873656925[38] = 1.0;
   out_4552675984873656925[39] = 0.0;
   out_4552675984873656925[40] = 0.0;
   out_4552675984873656925[41] = 0.0;
   out_4552675984873656925[42] = 0.0;
   out_4552675984873656925[43] = 0.0;
   out_4552675984873656925[44] = 0.0;
   out_4552675984873656925[45] = 0.0;
   out_4552675984873656925[46] = 0.0;
   out_4552675984873656925[47] = 0.0;
   out_4552675984873656925[48] = 0.0;
   out_4552675984873656925[49] = 0.0;
   out_4552675984873656925[50] = 0.0;
   out_4552675984873656925[51] = 0.0;
   out_4552675984873656925[52] = 0.0;
   out_4552675984873656925[53] = 0.0;
   out_4552675984873656925[54] = 0.0;
   out_4552675984873656925[55] = 0.0;
   out_4552675984873656925[56] = 0.0;
   out_4552675984873656925[57] = 1.0;
   out_4552675984873656925[58] = 0.0;
   out_4552675984873656925[59] = 0.0;
   out_4552675984873656925[60] = 0.0;
   out_4552675984873656925[61] = 0.0;
   out_4552675984873656925[62] = 0.0;
   out_4552675984873656925[63] = 0.0;
   out_4552675984873656925[64] = 0.0;
   out_4552675984873656925[65] = 0.0;
   out_4552675984873656925[66] = 0.0;
   out_4552675984873656925[67] = 0.0;
   out_4552675984873656925[68] = 0.0;
   out_4552675984873656925[69] = 0.0;
   out_4552675984873656925[70] = 0.0;
   out_4552675984873656925[71] = 0.0;
   out_4552675984873656925[72] = 0.0;
   out_4552675984873656925[73] = 0.0;
   out_4552675984873656925[74] = 0.0;
   out_4552675984873656925[75] = 0.0;
   out_4552675984873656925[76] = 1.0;
   out_4552675984873656925[77] = 0.0;
   out_4552675984873656925[78] = 0.0;
   out_4552675984873656925[79] = 0.0;
   out_4552675984873656925[80] = 0.0;
   out_4552675984873656925[81] = 0.0;
   out_4552675984873656925[82] = 0.0;
   out_4552675984873656925[83] = 0.0;
   out_4552675984873656925[84] = 0.0;
   out_4552675984873656925[85] = 0.0;
   out_4552675984873656925[86] = 0.0;
   out_4552675984873656925[87] = 0.0;
   out_4552675984873656925[88] = 0.0;
   out_4552675984873656925[89] = 0.0;
   out_4552675984873656925[90] = 0.0;
   out_4552675984873656925[91] = 0.0;
   out_4552675984873656925[92] = 0.0;
   out_4552675984873656925[93] = 0.0;
   out_4552675984873656925[94] = 0.0;
   out_4552675984873656925[95] = 1.0;
   out_4552675984873656925[96] = 0.0;
   out_4552675984873656925[97] = 0.0;
   out_4552675984873656925[98] = 0.0;
   out_4552675984873656925[99] = 0.0;
   out_4552675984873656925[100] = 0.0;
   out_4552675984873656925[101] = 0.0;
   out_4552675984873656925[102] = 0.0;
   out_4552675984873656925[103] = 0.0;
   out_4552675984873656925[104] = 0.0;
   out_4552675984873656925[105] = 0.0;
   out_4552675984873656925[106] = 0.0;
   out_4552675984873656925[107] = 0.0;
   out_4552675984873656925[108] = 0.0;
   out_4552675984873656925[109] = 0.0;
   out_4552675984873656925[110] = 0.0;
   out_4552675984873656925[111] = 0.0;
   out_4552675984873656925[112] = 0.0;
   out_4552675984873656925[113] = 0.0;
   out_4552675984873656925[114] = 1.0;
   out_4552675984873656925[115] = 0.0;
   out_4552675984873656925[116] = 0.0;
   out_4552675984873656925[117] = 0.0;
   out_4552675984873656925[118] = 0.0;
   out_4552675984873656925[119] = 0.0;
   out_4552675984873656925[120] = 0.0;
   out_4552675984873656925[121] = 0.0;
   out_4552675984873656925[122] = 0.0;
   out_4552675984873656925[123] = 0.0;
   out_4552675984873656925[124] = 0.0;
   out_4552675984873656925[125] = 0.0;
   out_4552675984873656925[126] = 0.0;
   out_4552675984873656925[127] = 0.0;
   out_4552675984873656925[128] = 0.0;
   out_4552675984873656925[129] = 0.0;
   out_4552675984873656925[130] = 0.0;
   out_4552675984873656925[131] = 0.0;
   out_4552675984873656925[132] = 0.0;
   out_4552675984873656925[133] = 1.0;
   out_4552675984873656925[134] = 0.0;
   out_4552675984873656925[135] = 0.0;
   out_4552675984873656925[136] = 0.0;
   out_4552675984873656925[137] = 0.0;
   out_4552675984873656925[138] = 0.0;
   out_4552675984873656925[139] = 0.0;
   out_4552675984873656925[140] = 0.0;
   out_4552675984873656925[141] = 0.0;
   out_4552675984873656925[142] = 0.0;
   out_4552675984873656925[143] = 0.0;
   out_4552675984873656925[144] = 0.0;
   out_4552675984873656925[145] = 0.0;
   out_4552675984873656925[146] = 0.0;
   out_4552675984873656925[147] = 0.0;
   out_4552675984873656925[148] = 0.0;
   out_4552675984873656925[149] = 0.0;
   out_4552675984873656925[150] = 0.0;
   out_4552675984873656925[151] = 0.0;
   out_4552675984873656925[152] = 1.0;
   out_4552675984873656925[153] = 0.0;
   out_4552675984873656925[154] = 0.0;
   out_4552675984873656925[155] = 0.0;
   out_4552675984873656925[156] = 0.0;
   out_4552675984873656925[157] = 0.0;
   out_4552675984873656925[158] = 0.0;
   out_4552675984873656925[159] = 0.0;
   out_4552675984873656925[160] = 0.0;
   out_4552675984873656925[161] = 0.0;
   out_4552675984873656925[162] = 0.0;
   out_4552675984873656925[163] = 0.0;
   out_4552675984873656925[164] = 0.0;
   out_4552675984873656925[165] = 0.0;
   out_4552675984873656925[166] = 0.0;
   out_4552675984873656925[167] = 0.0;
   out_4552675984873656925[168] = 0.0;
   out_4552675984873656925[169] = 0.0;
   out_4552675984873656925[170] = 0.0;
   out_4552675984873656925[171] = 1.0;
   out_4552675984873656925[172] = 0.0;
   out_4552675984873656925[173] = 0.0;
   out_4552675984873656925[174] = 0.0;
   out_4552675984873656925[175] = 0.0;
   out_4552675984873656925[176] = 0.0;
   out_4552675984873656925[177] = 0.0;
   out_4552675984873656925[178] = 0.0;
   out_4552675984873656925[179] = 0.0;
   out_4552675984873656925[180] = 0.0;
   out_4552675984873656925[181] = 0.0;
   out_4552675984873656925[182] = 0.0;
   out_4552675984873656925[183] = 0.0;
   out_4552675984873656925[184] = 0.0;
   out_4552675984873656925[185] = 0.0;
   out_4552675984873656925[186] = 0.0;
   out_4552675984873656925[187] = 0.0;
   out_4552675984873656925[188] = 0.0;
   out_4552675984873656925[189] = 0.0;
   out_4552675984873656925[190] = 1.0;
   out_4552675984873656925[191] = 0.0;
   out_4552675984873656925[192] = 0.0;
   out_4552675984873656925[193] = 0.0;
   out_4552675984873656925[194] = 0.0;
   out_4552675984873656925[195] = 0.0;
   out_4552675984873656925[196] = 0.0;
   out_4552675984873656925[197] = 0.0;
   out_4552675984873656925[198] = 0.0;
   out_4552675984873656925[199] = 0.0;
   out_4552675984873656925[200] = 0.0;
   out_4552675984873656925[201] = 0.0;
   out_4552675984873656925[202] = 0.0;
   out_4552675984873656925[203] = 0.0;
   out_4552675984873656925[204] = 0.0;
   out_4552675984873656925[205] = 0.0;
   out_4552675984873656925[206] = 0.0;
   out_4552675984873656925[207] = 0.0;
   out_4552675984873656925[208] = 0.0;
   out_4552675984873656925[209] = 1.0;
   out_4552675984873656925[210] = 0.0;
   out_4552675984873656925[211] = 0.0;
   out_4552675984873656925[212] = 0.0;
   out_4552675984873656925[213] = 0.0;
   out_4552675984873656925[214] = 0.0;
   out_4552675984873656925[215] = 0.0;
   out_4552675984873656925[216] = 0.0;
   out_4552675984873656925[217] = 0.0;
   out_4552675984873656925[218] = 0.0;
   out_4552675984873656925[219] = 0.0;
   out_4552675984873656925[220] = 0.0;
   out_4552675984873656925[221] = 0.0;
   out_4552675984873656925[222] = 0.0;
   out_4552675984873656925[223] = 0.0;
   out_4552675984873656925[224] = 0.0;
   out_4552675984873656925[225] = 0.0;
   out_4552675984873656925[226] = 0.0;
   out_4552675984873656925[227] = 0.0;
   out_4552675984873656925[228] = 1.0;
   out_4552675984873656925[229] = 0.0;
   out_4552675984873656925[230] = 0.0;
   out_4552675984873656925[231] = 0.0;
   out_4552675984873656925[232] = 0.0;
   out_4552675984873656925[233] = 0.0;
   out_4552675984873656925[234] = 0.0;
   out_4552675984873656925[235] = 0.0;
   out_4552675984873656925[236] = 0.0;
   out_4552675984873656925[237] = 0.0;
   out_4552675984873656925[238] = 0.0;
   out_4552675984873656925[239] = 0.0;
   out_4552675984873656925[240] = 0.0;
   out_4552675984873656925[241] = 0.0;
   out_4552675984873656925[242] = 0.0;
   out_4552675984873656925[243] = 0.0;
   out_4552675984873656925[244] = 0.0;
   out_4552675984873656925[245] = 0.0;
   out_4552675984873656925[246] = 0.0;
   out_4552675984873656925[247] = 1.0;
   out_4552675984873656925[248] = 0.0;
   out_4552675984873656925[249] = 0.0;
   out_4552675984873656925[250] = 0.0;
   out_4552675984873656925[251] = 0.0;
   out_4552675984873656925[252] = 0.0;
   out_4552675984873656925[253] = 0.0;
   out_4552675984873656925[254] = 0.0;
   out_4552675984873656925[255] = 0.0;
   out_4552675984873656925[256] = 0.0;
   out_4552675984873656925[257] = 0.0;
   out_4552675984873656925[258] = 0.0;
   out_4552675984873656925[259] = 0.0;
   out_4552675984873656925[260] = 0.0;
   out_4552675984873656925[261] = 0.0;
   out_4552675984873656925[262] = 0.0;
   out_4552675984873656925[263] = 0.0;
   out_4552675984873656925[264] = 0.0;
   out_4552675984873656925[265] = 0.0;
   out_4552675984873656925[266] = 1.0;
   out_4552675984873656925[267] = 0.0;
   out_4552675984873656925[268] = 0.0;
   out_4552675984873656925[269] = 0.0;
   out_4552675984873656925[270] = 0.0;
   out_4552675984873656925[271] = 0.0;
   out_4552675984873656925[272] = 0.0;
   out_4552675984873656925[273] = 0.0;
   out_4552675984873656925[274] = 0.0;
   out_4552675984873656925[275] = 0.0;
   out_4552675984873656925[276] = 0.0;
   out_4552675984873656925[277] = 0.0;
   out_4552675984873656925[278] = 0.0;
   out_4552675984873656925[279] = 0.0;
   out_4552675984873656925[280] = 0.0;
   out_4552675984873656925[281] = 0.0;
   out_4552675984873656925[282] = 0.0;
   out_4552675984873656925[283] = 0.0;
   out_4552675984873656925[284] = 0.0;
   out_4552675984873656925[285] = 1.0;
   out_4552675984873656925[286] = 0.0;
   out_4552675984873656925[287] = 0.0;
   out_4552675984873656925[288] = 0.0;
   out_4552675984873656925[289] = 0.0;
   out_4552675984873656925[290] = 0.0;
   out_4552675984873656925[291] = 0.0;
   out_4552675984873656925[292] = 0.0;
   out_4552675984873656925[293] = 0.0;
   out_4552675984873656925[294] = 0.0;
   out_4552675984873656925[295] = 0.0;
   out_4552675984873656925[296] = 0.0;
   out_4552675984873656925[297] = 0.0;
   out_4552675984873656925[298] = 0.0;
   out_4552675984873656925[299] = 0.0;
   out_4552675984873656925[300] = 0.0;
   out_4552675984873656925[301] = 0.0;
   out_4552675984873656925[302] = 0.0;
   out_4552675984873656925[303] = 0.0;
   out_4552675984873656925[304] = 1.0;
   out_4552675984873656925[305] = 0.0;
   out_4552675984873656925[306] = 0.0;
   out_4552675984873656925[307] = 0.0;
   out_4552675984873656925[308] = 0.0;
   out_4552675984873656925[309] = 0.0;
   out_4552675984873656925[310] = 0.0;
   out_4552675984873656925[311] = 0.0;
   out_4552675984873656925[312] = 0.0;
   out_4552675984873656925[313] = 0.0;
   out_4552675984873656925[314] = 0.0;
   out_4552675984873656925[315] = 0.0;
   out_4552675984873656925[316] = 0.0;
   out_4552675984873656925[317] = 0.0;
   out_4552675984873656925[318] = 0.0;
   out_4552675984873656925[319] = 0.0;
   out_4552675984873656925[320] = 0.0;
   out_4552675984873656925[321] = 0.0;
   out_4552675984873656925[322] = 0.0;
   out_4552675984873656925[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_797316175315009189) {
   out_797316175315009189[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_797316175315009189[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_797316175315009189[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_797316175315009189[3] = dt*state[12] + state[3];
   out_797316175315009189[4] = dt*state[13] + state[4];
   out_797316175315009189[5] = dt*state[14] + state[5];
   out_797316175315009189[6] = state[6];
   out_797316175315009189[7] = state[7];
   out_797316175315009189[8] = state[8];
   out_797316175315009189[9] = state[9];
   out_797316175315009189[10] = state[10];
   out_797316175315009189[11] = state[11];
   out_797316175315009189[12] = state[12];
   out_797316175315009189[13] = state[13];
   out_797316175315009189[14] = state[14];
   out_797316175315009189[15] = state[15];
   out_797316175315009189[16] = state[16];
   out_797316175315009189[17] = state[17];
}
void F_fun(double *state, double dt, double *out_8851536651187644350) {
   out_8851536651187644350[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8851536651187644350[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8851536651187644350[2] = 0;
   out_8851536651187644350[3] = 0;
   out_8851536651187644350[4] = 0;
   out_8851536651187644350[5] = 0;
   out_8851536651187644350[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8851536651187644350[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8851536651187644350[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_8851536651187644350[9] = 0;
   out_8851536651187644350[10] = 0;
   out_8851536651187644350[11] = 0;
   out_8851536651187644350[12] = 0;
   out_8851536651187644350[13] = 0;
   out_8851536651187644350[14] = 0;
   out_8851536651187644350[15] = 0;
   out_8851536651187644350[16] = 0;
   out_8851536651187644350[17] = 0;
   out_8851536651187644350[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8851536651187644350[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8851536651187644350[20] = 0;
   out_8851536651187644350[21] = 0;
   out_8851536651187644350[22] = 0;
   out_8851536651187644350[23] = 0;
   out_8851536651187644350[24] = 0;
   out_8851536651187644350[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8851536651187644350[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_8851536651187644350[27] = 0;
   out_8851536651187644350[28] = 0;
   out_8851536651187644350[29] = 0;
   out_8851536651187644350[30] = 0;
   out_8851536651187644350[31] = 0;
   out_8851536651187644350[32] = 0;
   out_8851536651187644350[33] = 0;
   out_8851536651187644350[34] = 0;
   out_8851536651187644350[35] = 0;
   out_8851536651187644350[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8851536651187644350[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8851536651187644350[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8851536651187644350[39] = 0;
   out_8851536651187644350[40] = 0;
   out_8851536651187644350[41] = 0;
   out_8851536651187644350[42] = 0;
   out_8851536651187644350[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8851536651187644350[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_8851536651187644350[45] = 0;
   out_8851536651187644350[46] = 0;
   out_8851536651187644350[47] = 0;
   out_8851536651187644350[48] = 0;
   out_8851536651187644350[49] = 0;
   out_8851536651187644350[50] = 0;
   out_8851536651187644350[51] = 0;
   out_8851536651187644350[52] = 0;
   out_8851536651187644350[53] = 0;
   out_8851536651187644350[54] = 0;
   out_8851536651187644350[55] = 0;
   out_8851536651187644350[56] = 0;
   out_8851536651187644350[57] = 1;
   out_8851536651187644350[58] = 0;
   out_8851536651187644350[59] = 0;
   out_8851536651187644350[60] = 0;
   out_8851536651187644350[61] = 0;
   out_8851536651187644350[62] = 0;
   out_8851536651187644350[63] = 0;
   out_8851536651187644350[64] = 0;
   out_8851536651187644350[65] = 0;
   out_8851536651187644350[66] = dt;
   out_8851536651187644350[67] = 0;
   out_8851536651187644350[68] = 0;
   out_8851536651187644350[69] = 0;
   out_8851536651187644350[70] = 0;
   out_8851536651187644350[71] = 0;
   out_8851536651187644350[72] = 0;
   out_8851536651187644350[73] = 0;
   out_8851536651187644350[74] = 0;
   out_8851536651187644350[75] = 0;
   out_8851536651187644350[76] = 1;
   out_8851536651187644350[77] = 0;
   out_8851536651187644350[78] = 0;
   out_8851536651187644350[79] = 0;
   out_8851536651187644350[80] = 0;
   out_8851536651187644350[81] = 0;
   out_8851536651187644350[82] = 0;
   out_8851536651187644350[83] = 0;
   out_8851536651187644350[84] = 0;
   out_8851536651187644350[85] = dt;
   out_8851536651187644350[86] = 0;
   out_8851536651187644350[87] = 0;
   out_8851536651187644350[88] = 0;
   out_8851536651187644350[89] = 0;
   out_8851536651187644350[90] = 0;
   out_8851536651187644350[91] = 0;
   out_8851536651187644350[92] = 0;
   out_8851536651187644350[93] = 0;
   out_8851536651187644350[94] = 0;
   out_8851536651187644350[95] = 1;
   out_8851536651187644350[96] = 0;
   out_8851536651187644350[97] = 0;
   out_8851536651187644350[98] = 0;
   out_8851536651187644350[99] = 0;
   out_8851536651187644350[100] = 0;
   out_8851536651187644350[101] = 0;
   out_8851536651187644350[102] = 0;
   out_8851536651187644350[103] = 0;
   out_8851536651187644350[104] = dt;
   out_8851536651187644350[105] = 0;
   out_8851536651187644350[106] = 0;
   out_8851536651187644350[107] = 0;
   out_8851536651187644350[108] = 0;
   out_8851536651187644350[109] = 0;
   out_8851536651187644350[110] = 0;
   out_8851536651187644350[111] = 0;
   out_8851536651187644350[112] = 0;
   out_8851536651187644350[113] = 0;
   out_8851536651187644350[114] = 1;
   out_8851536651187644350[115] = 0;
   out_8851536651187644350[116] = 0;
   out_8851536651187644350[117] = 0;
   out_8851536651187644350[118] = 0;
   out_8851536651187644350[119] = 0;
   out_8851536651187644350[120] = 0;
   out_8851536651187644350[121] = 0;
   out_8851536651187644350[122] = 0;
   out_8851536651187644350[123] = 0;
   out_8851536651187644350[124] = 0;
   out_8851536651187644350[125] = 0;
   out_8851536651187644350[126] = 0;
   out_8851536651187644350[127] = 0;
   out_8851536651187644350[128] = 0;
   out_8851536651187644350[129] = 0;
   out_8851536651187644350[130] = 0;
   out_8851536651187644350[131] = 0;
   out_8851536651187644350[132] = 0;
   out_8851536651187644350[133] = 1;
   out_8851536651187644350[134] = 0;
   out_8851536651187644350[135] = 0;
   out_8851536651187644350[136] = 0;
   out_8851536651187644350[137] = 0;
   out_8851536651187644350[138] = 0;
   out_8851536651187644350[139] = 0;
   out_8851536651187644350[140] = 0;
   out_8851536651187644350[141] = 0;
   out_8851536651187644350[142] = 0;
   out_8851536651187644350[143] = 0;
   out_8851536651187644350[144] = 0;
   out_8851536651187644350[145] = 0;
   out_8851536651187644350[146] = 0;
   out_8851536651187644350[147] = 0;
   out_8851536651187644350[148] = 0;
   out_8851536651187644350[149] = 0;
   out_8851536651187644350[150] = 0;
   out_8851536651187644350[151] = 0;
   out_8851536651187644350[152] = 1;
   out_8851536651187644350[153] = 0;
   out_8851536651187644350[154] = 0;
   out_8851536651187644350[155] = 0;
   out_8851536651187644350[156] = 0;
   out_8851536651187644350[157] = 0;
   out_8851536651187644350[158] = 0;
   out_8851536651187644350[159] = 0;
   out_8851536651187644350[160] = 0;
   out_8851536651187644350[161] = 0;
   out_8851536651187644350[162] = 0;
   out_8851536651187644350[163] = 0;
   out_8851536651187644350[164] = 0;
   out_8851536651187644350[165] = 0;
   out_8851536651187644350[166] = 0;
   out_8851536651187644350[167] = 0;
   out_8851536651187644350[168] = 0;
   out_8851536651187644350[169] = 0;
   out_8851536651187644350[170] = 0;
   out_8851536651187644350[171] = 1;
   out_8851536651187644350[172] = 0;
   out_8851536651187644350[173] = 0;
   out_8851536651187644350[174] = 0;
   out_8851536651187644350[175] = 0;
   out_8851536651187644350[176] = 0;
   out_8851536651187644350[177] = 0;
   out_8851536651187644350[178] = 0;
   out_8851536651187644350[179] = 0;
   out_8851536651187644350[180] = 0;
   out_8851536651187644350[181] = 0;
   out_8851536651187644350[182] = 0;
   out_8851536651187644350[183] = 0;
   out_8851536651187644350[184] = 0;
   out_8851536651187644350[185] = 0;
   out_8851536651187644350[186] = 0;
   out_8851536651187644350[187] = 0;
   out_8851536651187644350[188] = 0;
   out_8851536651187644350[189] = 0;
   out_8851536651187644350[190] = 1;
   out_8851536651187644350[191] = 0;
   out_8851536651187644350[192] = 0;
   out_8851536651187644350[193] = 0;
   out_8851536651187644350[194] = 0;
   out_8851536651187644350[195] = 0;
   out_8851536651187644350[196] = 0;
   out_8851536651187644350[197] = 0;
   out_8851536651187644350[198] = 0;
   out_8851536651187644350[199] = 0;
   out_8851536651187644350[200] = 0;
   out_8851536651187644350[201] = 0;
   out_8851536651187644350[202] = 0;
   out_8851536651187644350[203] = 0;
   out_8851536651187644350[204] = 0;
   out_8851536651187644350[205] = 0;
   out_8851536651187644350[206] = 0;
   out_8851536651187644350[207] = 0;
   out_8851536651187644350[208] = 0;
   out_8851536651187644350[209] = 1;
   out_8851536651187644350[210] = 0;
   out_8851536651187644350[211] = 0;
   out_8851536651187644350[212] = 0;
   out_8851536651187644350[213] = 0;
   out_8851536651187644350[214] = 0;
   out_8851536651187644350[215] = 0;
   out_8851536651187644350[216] = 0;
   out_8851536651187644350[217] = 0;
   out_8851536651187644350[218] = 0;
   out_8851536651187644350[219] = 0;
   out_8851536651187644350[220] = 0;
   out_8851536651187644350[221] = 0;
   out_8851536651187644350[222] = 0;
   out_8851536651187644350[223] = 0;
   out_8851536651187644350[224] = 0;
   out_8851536651187644350[225] = 0;
   out_8851536651187644350[226] = 0;
   out_8851536651187644350[227] = 0;
   out_8851536651187644350[228] = 1;
   out_8851536651187644350[229] = 0;
   out_8851536651187644350[230] = 0;
   out_8851536651187644350[231] = 0;
   out_8851536651187644350[232] = 0;
   out_8851536651187644350[233] = 0;
   out_8851536651187644350[234] = 0;
   out_8851536651187644350[235] = 0;
   out_8851536651187644350[236] = 0;
   out_8851536651187644350[237] = 0;
   out_8851536651187644350[238] = 0;
   out_8851536651187644350[239] = 0;
   out_8851536651187644350[240] = 0;
   out_8851536651187644350[241] = 0;
   out_8851536651187644350[242] = 0;
   out_8851536651187644350[243] = 0;
   out_8851536651187644350[244] = 0;
   out_8851536651187644350[245] = 0;
   out_8851536651187644350[246] = 0;
   out_8851536651187644350[247] = 1;
   out_8851536651187644350[248] = 0;
   out_8851536651187644350[249] = 0;
   out_8851536651187644350[250] = 0;
   out_8851536651187644350[251] = 0;
   out_8851536651187644350[252] = 0;
   out_8851536651187644350[253] = 0;
   out_8851536651187644350[254] = 0;
   out_8851536651187644350[255] = 0;
   out_8851536651187644350[256] = 0;
   out_8851536651187644350[257] = 0;
   out_8851536651187644350[258] = 0;
   out_8851536651187644350[259] = 0;
   out_8851536651187644350[260] = 0;
   out_8851536651187644350[261] = 0;
   out_8851536651187644350[262] = 0;
   out_8851536651187644350[263] = 0;
   out_8851536651187644350[264] = 0;
   out_8851536651187644350[265] = 0;
   out_8851536651187644350[266] = 1;
   out_8851536651187644350[267] = 0;
   out_8851536651187644350[268] = 0;
   out_8851536651187644350[269] = 0;
   out_8851536651187644350[270] = 0;
   out_8851536651187644350[271] = 0;
   out_8851536651187644350[272] = 0;
   out_8851536651187644350[273] = 0;
   out_8851536651187644350[274] = 0;
   out_8851536651187644350[275] = 0;
   out_8851536651187644350[276] = 0;
   out_8851536651187644350[277] = 0;
   out_8851536651187644350[278] = 0;
   out_8851536651187644350[279] = 0;
   out_8851536651187644350[280] = 0;
   out_8851536651187644350[281] = 0;
   out_8851536651187644350[282] = 0;
   out_8851536651187644350[283] = 0;
   out_8851536651187644350[284] = 0;
   out_8851536651187644350[285] = 1;
   out_8851536651187644350[286] = 0;
   out_8851536651187644350[287] = 0;
   out_8851536651187644350[288] = 0;
   out_8851536651187644350[289] = 0;
   out_8851536651187644350[290] = 0;
   out_8851536651187644350[291] = 0;
   out_8851536651187644350[292] = 0;
   out_8851536651187644350[293] = 0;
   out_8851536651187644350[294] = 0;
   out_8851536651187644350[295] = 0;
   out_8851536651187644350[296] = 0;
   out_8851536651187644350[297] = 0;
   out_8851536651187644350[298] = 0;
   out_8851536651187644350[299] = 0;
   out_8851536651187644350[300] = 0;
   out_8851536651187644350[301] = 0;
   out_8851536651187644350[302] = 0;
   out_8851536651187644350[303] = 0;
   out_8851536651187644350[304] = 1;
   out_8851536651187644350[305] = 0;
   out_8851536651187644350[306] = 0;
   out_8851536651187644350[307] = 0;
   out_8851536651187644350[308] = 0;
   out_8851536651187644350[309] = 0;
   out_8851536651187644350[310] = 0;
   out_8851536651187644350[311] = 0;
   out_8851536651187644350[312] = 0;
   out_8851536651187644350[313] = 0;
   out_8851536651187644350[314] = 0;
   out_8851536651187644350[315] = 0;
   out_8851536651187644350[316] = 0;
   out_8851536651187644350[317] = 0;
   out_8851536651187644350[318] = 0;
   out_8851536651187644350[319] = 0;
   out_8851536651187644350[320] = 0;
   out_8851536651187644350[321] = 0;
   out_8851536651187644350[322] = 0;
   out_8851536651187644350[323] = 1;
}
void h_4(double *state, double *unused, double *out_7492665059917478828) {
   out_7492665059917478828[0] = state[6] + state[9];
   out_7492665059917478828[1] = state[7] + state[10];
   out_7492665059917478828[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_551349039793705221) {
   out_551349039793705221[0] = 0;
   out_551349039793705221[1] = 0;
   out_551349039793705221[2] = 0;
   out_551349039793705221[3] = 0;
   out_551349039793705221[4] = 0;
   out_551349039793705221[5] = 0;
   out_551349039793705221[6] = 1;
   out_551349039793705221[7] = 0;
   out_551349039793705221[8] = 0;
   out_551349039793705221[9] = 1;
   out_551349039793705221[10] = 0;
   out_551349039793705221[11] = 0;
   out_551349039793705221[12] = 0;
   out_551349039793705221[13] = 0;
   out_551349039793705221[14] = 0;
   out_551349039793705221[15] = 0;
   out_551349039793705221[16] = 0;
   out_551349039793705221[17] = 0;
   out_551349039793705221[18] = 0;
   out_551349039793705221[19] = 0;
   out_551349039793705221[20] = 0;
   out_551349039793705221[21] = 0;
   out_551349039793705221[22] = 0;
   out_551349039793705221[23] = 0;
   out_551349039793705221[24] = 0;
   out_551349039793705221[25] = 1;
   out_551349039793705221[26] = 0;
   out_551349039793705221[27] = 0;
   out_551349039793705221[28] = 1;
   out_551349039793705221[29] = 0;
   out_551349039793705221[30] = 0;
   out_551349039793705221[31] = 0;
   out_551349039793705221[32] = 0;
   out_551349039793705221[33] = 0;
   out_551349039793705221[34] = 0;
   out_551349039793705221[35] = 0;
   out_551349039793705221[36] = 0;
   out_551349039793705221[37] = 0;
   out_551349039793705221[38] = 0;
   out_551349039793705221[39] = 0;
   out_551349039793705221[40] = 0;
   out_551349039793705221[41] = 0;
   out_551349039793705221[42] = 0;
   out_551349039793705221[43] = 0;
   out_551349039793705221[44] = 1;
   out_551349039793705221[45] = 0;
   out_551349039793705221[46] = 0;
   out_551349039793705221[47] = 1;
   out_551349039793705221[48] = 0;
   out_551349039793705221[49] = 0;
   out_551349039793705221[50] = 0;
   out_551349039793705221[51] = 0;
   out_551349039793705221[52] = 0;
   out_551349039793705221[53] = 0;
}
void h_10(double *state, double *unused, double *out_6008892163147424451) {
   out_6008892163147424451[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_6008892163147424451[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_6008892163147424451[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_2003727754766761951) {
   out_2003727754766761951[0] = 0;
   out_2003727754766761951[1] = 9.8100000000000005*cos(state[1]);
   out_2003727754766761951[2] = 0;
   out_2003727754766761951[3] = 0;
   out_2003727754766761951[4] = -state[8];
   out_2003727754766761951[5] = state[7];
   out_2003727754766761951[6] = 0;
   out_2003727754766761951[7] = state[5];
   out_2003727754766761951[8] = -state[4];
   out_2003727754766761951[9] = 0;
   out_2003727754766761951[10] = 0;
   out_2003727754766761951[11] = 0;
   out_2003727754766761951[12] = 1;
   out_2003727754766761951[13] = 0;
   out_2003727754766761951[14] = 0;
   out_2003727754766761951[15] = 1;
   out_2003727754766761951[16] = 0;
   out_2003727754766761951[17] = 0;
   out_2003727754766761951[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_2003727754766761951[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_2003727754766761951[20] = 0;
   out_2003727754766761951[21] = state[8];
   out_2003727754766761951[22] = 0;
   out_2003727754766761951[23] = -state[6];
   out_2003727754766761951[24] = -state[5];
   out_2003727754766761951[25] = 0;
   out_2003727754766761951[26] = state[3];
   out_2003727754766761951[27] = 0;
   out_2003727754766761951[28] = 0;
   out_2003727754766761951[29] = 0;
   out_2003727754766761951[30] = 0;
   out_2003727754766761951[31] = 1;
   out_2003727754766761951[32] = 0;
   out_2003727754766761951[33] = 0;
   out_2003727754766761951[34] = 1;
   out_2003727754766761951[35] = 0;
   out_2003727754766761951[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_2003727754766761951[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_2003727754766761951[38] = 0;
   out_2003727754766761951[39] = -state[7];
   out_2003727754766761951[40] = state[6];
   out_2003727754766761951[41] = 0;
   out_2003727754766761951[42] = state[4];
   out_2003727754766761951[43] = -state[3];
   out_2003727754766761951[44] = 0;
   out_2003727754766761951[45] = 0;
   out_2003727754766761951[46] = 0;
   out_2003727754766761951[47] = 0;
   out_2003727754766761951[48] = 0;
   out_2003727754766761951[49] = 0;
   out_2003727754766761951[50] = 1;
   out_2003727754766761951[51] = 0;
   out_2003727754766761951[52] = 0;
   out_2003727754766761951[53] = 1;
}
void h_13(double *state, double *unused, double *out_1957214797422680194) {
   out_1957214797422680194[0] = state[3];
   out_1957214797422680194[1] = state[4];
   out_1957214797422680194[2] = state[5];
}
void H_13(double *state, double *unused, double *out_8161980248110406150) {
   out_8161980248110406150[0] = 0;
   out_8161980248110406150[1] = 0;
   out_8161980248110406150[2] = 0;
   out_8161980248110406150[3] = 1;
   out_8161980248110406150[4] = 0;
   out_8161980248110406150[5] = 0;
   out_8161980248110406150[6] = 0;
   out_8161980248110406150[7] = 0;
   out_8161980248110406150[8] = 0;
   out_8161980248110406150[9] = 0;
   out_8161980248110406150[10] = 0;
   out_8161980248110406150[11] = 0;
   out_8161980248110406150[12] = 0;
   out_8161980248110406150[13] = 0;
   out_8161980248110406150[14] = 0;
   out_8161980248110406150[15] = 0;
   out_8161980248110406150[16] = 0;
   out_8161980248110406150[17] = 0;
   out_8161980248110406150[18] = 0;
   out_8161980248110406150[19] = 0;
   out_8161980248110406150[20] = 0;
   out_8161980248110406150[21] = 0;
   out_8161980248110406150[22] = 1;
   out_8161980248110406150[23] = 0;
   out_8161980248110406150[24] = 0;
   out_8161980248110406150[25] = 0;
   out_8161980248110406150[26] = 0;
   out_8161980248110406150[27] = 0;
   out_8161980248110406150[28] = 0;
   out_8161980248110406150[29] = 0;
   out_8161980248110406150[30] = 0;
   out_8161980248110406150[31] = 0;
   out_8161980248110406150[32] = 0;
   out_8161980248110406150[33] = 0;
   out_8161980248110406150[34] = 0;
   out_8161980248110406150[35] = 0;
   out_8161980248110406150[36] = 0;
   out_8161980248110406150[37] = 0;
   out_8161980248110406150[38] = 0;
   out_8161980248110406150[39] = 0;
   out_8161980248110406150[40] = 0;
   out_8161980248110406150[41] = 1;
   out_8161980248110406150[42] = 0;
   out_8161980248110406150[43] = 0;
   out_8161980248110406150[44] = 0;
   out_8161980248110406150[45] = 0;
   out_8161980248110406150[46] = 0;
   out_8161980248110406150[47] = 0;
   out_8161980248110406150[48] = 0;
   out_8161980248110406150[49] = 0;
   out_8161980248110406150[50] = 0;
   out_8161980248110406150[51] = 0;
   out_8161980248110406150[52] = 0;
   out_8161980248110406150[53] = 0;
}
void h_14(double *state, double *unused, double *out_7138668061445931323) {
   out_7138668061445931323[0] = state[6];
   out_7138668061445931323[1] = state[7];
   out_7138668061445931323[2] = state[8];
}
void H_14(double *state, double *unused, double *out_4514589896133189750) {
   out_4514589896133189750[0] = 0;
   out_4514589896133189750[1] = 0;
   out_4514589896133189750[2] = 0;
   out_4514589896133189750[3] = 0;
   out_4514589896133189750[4] = 0;
   out_4514589896133189750[5] = 0;
   out_4514589896133189750[6] = 1;
   out_4514589896133189750[7] = 0;
   out_4514589896133189750[8] = 0;
   out_4514589896133189750[9] = 0;
   out_4514589896133189750[10] = 0;
   out_4514589896133189750[11] = 0;
   out_4514589896133189750[12] = 0;
   out_4514589896133189750[13] = 0;
   out_4514589896133189750[14] = 0;
   out_4514589896133189750[15] = 0;
   out_4514589896133189750[16] = 0;
   out_4514589896133189750[17] = 0;
   out_4514589896133189750[18] = 0;
   out_4514589896133189750[19] = 0;
   out_4514589896133189750[20] = 0;
   out_4514589896133189750[21] = 0;
   out_4514589896133189750[22] = 0;
   out_4514589896133189750[23] = 0;
   out_4514589896133189750[24] = 0;
   out_4514589896133189750[25] = 1;
   out_4514589896133189750[26] = 0;
   out_4514589896133189750[27] = 0;
   out_4514589896133189750[28] = 0;
   out_4514589896133189750[29] = 0;
   out_4514589896133189750[30] = 0;
   out_4514589896133189750[31] = 0;
   out_4514589896133189750[32] = 0;
   out_4514589896133189750[33] = 0;
   out_4514589896133189750[34] = 0;
   out_4514589896133189750[35] = 0;
   out_4514589896133189750[36] = 0;
   out_4514589896133189750[37] = 0;
   out_4514589896133189750[38] = 0;
   out_4514589896133189750[39] = 0;
   out_4514589896133189750[40] = 0;
   out_4514589896133189750[41] = 0;
   out_4514589896133189750[42] = 0;
   out_4514589896133189750[43] = 0;
   out_4514589896133189750[44] = 1;
   out_4514589896133189750[45] = 0;
   out_4514589896133189750[46] = 0;
   out_4514589896133189750[47] = 0;
   out_4514589896133189750[48] = 0;
   out_4514589896133189750[49] = 0;
   out_4514589896133189750[50] = 0;
   out_4514589896133189750[51] = 0;
   out_4514589896133189750[52] = 0;
   out_4514589896133189750[53] = 0;
}
#include <eigen3/Eigen/Dense>
#include <iostream>

typedef Eigen::Matrix<double, DIM, DIM, Eigen::RowMajor> DDM;
typedef Eigen::Matrix<double, EDIM, EDIM, Eigen::RowMajor> EEM;
typedef Eigen::Matrix<double, DIM, EDIM, Eigen::RowMajor> DEM;

void predict(double *in_x, double *in_P, double *in_Q, double dt) {
  typedef Eigen::Matrix<double, MEDIM, MEDIM, Eigen::RowMajor> RRM;

  double nx[DIM] = {0};
  double in_F[EDIM*EDIM] = {0};

  // functions from sympy
  f_fun(in_x, dt, nx);
  F_fun(in_x, dt, in_F);


  EEM F(in_F);
  EEM P(in_P);
  EEM Q(in_Q);

  RRM F_main = F.topLeftCorner(MEDIM, MEDIM);
  P.topLeftCorner(MEDIM, MEDIM) = (F_main * P.topLeftCorner(MEDIM, MEDIM)) * F_main.transpose();
  P.topRightCorner(MEDIM, EDIM - MEDIM) = F_main * P.topRightCorner(MEDIM, EDIM - MEDIM);
  P.bottomLeftCorner(EDIM - MEDIM, MEDIM) = P.bottomLeftCorner(EDIM - MEDIM, MEDIM) * F_main.transpose();

  P = P + dt*Q;

  // copy out state
  memcpy(in_x, nx, DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
}

// note: extra_args dim only correct when null space projecting
// otherwise 1
template <int ZDIM, int EADIM, bool MAHA_TEST>
void update(double *in_x, double *in_P, Hfun h_fun, Hfun H_fun, Hfun Hea_fun, double *in_z, double *in_R, double *in_ea, double MAHA_THRESHOLD) {
  typedef Eigen::Matrix<double, ZDIM, ZDIM, Eigen::RowMajor> ZZM;
  typedef Eigen::Matrix<double, ZDIM, DIM, Eigen::RowMajor> ZDM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, EDIM, Eigen::RowMajor> XEM;
  //typedef Eigen::Matrix<double, EDIM, ZDIM, Eigen::RowMajor> EZM;
  typedef Eigen::Matrix<double, Eigen::Dynamic, 1> X1M;
  typedef Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> XXM;

  double in_hx[ZDIM] = {0};
  double in_H[ZDIM * DIM] = {0};
  double in_H_mod[EDIM * DIM] = {0};
  double delta_x[EDIM] = {0};
  double x_new[DIM] = {0};


  // state x, P
  Eigen::Matrix<double, ZDIM, 1> z(in_z);
  EEM P(in_P);
  ZZM pre_R(in_R);

  // functions from sympy
  h_fun(in_x, in_ea, in_hx);
  H_fun(in_x, in_ea, in_H);
  ZDM pre_H(in_H);

  // get y (y = z - hx)
  Eigen::Matrix<double, ZDIM, 1> pre_y(in_hx); pre_y = z - pre_y;
  X1M y; XXM H; XXM R;
  if (Hea_fun){
    typedef Eigen::Matrix<double, ZDIM, EADIM, Eigen::RowMajor> ZAM;
    double in_Hea[ZDIM * EADIM] = {0};
    Hea_fun(in_x, in_ea, in_Hea);
    ZAM Hea(in_Hea);
    XXM A = Hea.transpose().fullPivLu().kernel();


    y = A.transpose() * pre_y;
    H = A.transpose() * pre_H;
    R = A.transpose() * pre_R * A;
  } else {
    y = pre_y;
    H = pre_H;
    R = pre_R;
  }
  // get modified H
  H_mod_fun(in_x, in_H_mod);
  DEM H_mod(in_H_mod);
  XEM H_err = H * H_mod;

  // Do mahalobis distance test
  if (MAHA_TEST){
    XXM a = (H_err * P * H_err.transpose() + R).inverse();
    double maha_dist = y.transpose() * a * y;
    if (maha_dist > MAHA_THRESHOLD){
      R = 1.0e16 * R;
    }
  }

  // Outlier resilient weighting
  double weight = 1;//(1.5)/(1 + y.squaredNorm()/R.sum());

  // kalman gains and I_KH
  XXM S = ((H_err * P) * H_err.transpose()) + R/weight;
  XEM KT = S.fullPivLu().solve(H_err * P.transpose());
  //EZM K = KT.transpose(); TODO: WHY DOES THIS NOT COMPILE?
  //EZM K = S.fullPivLu().solve(H_err * P.transpose()).transpose();
  //std::cout << "Here is the matrix rot:\n" << K << std::endl;
  EEM I_KH = Eigen::Matrix<double, EDIM, EDIM>::Identity() - (KT.transpose() * H_err);

  // update state by injecting dx
  Eigen::Matrix<double, EDIM, 1> dx(delta_x);
  dx  = (KT.transpose() * y);
  memcpy(delta_x, dx.data(), EDIM * sizeof(double));
  err_fun(in_x, delta_x, x_new);
  Eigen::Matrix<double, DIM, 1> x(x_new);

  // update cov
  P = ((I_KH * P) * I_KH.transpose()) + ((KT.transpose() * R) * KT);

  // copy out state
  memcpy(in_x, x.data(), DIM * sizeof(double));
  memcpy(in_P, P.data(), EDIM * EDIM * sizeof(double));
  memcpy(in_z, y.data(), y.rows() * sizeof(double));
}




}
extern "C" {

void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_4, H_4, NULL, in_z, in_R, in_ea, MAHA_THRESH_4);
}
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_10, H_10, NULL, in_z, in_R, in_ea, MAHA_THRESH_10);
}
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_13, H_13, NULL, in_z, in_R, in_ea, MAHA_THRESH_13);
}
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea) {
  update<3, 3, 0>(in_x, in_P, h_14, H_14, NULL, in_z, in_R, in_ea, MAHA_THRESH_14);
}
void pose_err_fun(double *nom_x, double *delta_x, double *out_2169963347835767248) {
  err_fun(nom_x, delta_x, out_2169963347835767248);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_8717741372568958082) {
  inv_err_fun(nom_x, true_x, out_8717741372568958082);
}
void pose_H_mod_fun(double *state, double *out_4552675984873656925) {
  H_mod_fun(state, out_4552675984873656925);
}
void pose_f_fun(double *state, double dt, double *out_797316175315009189) {
  f_fun(state,  dt, out_797316175315009189);
}
void pose_F_fun(double *state, double dt, double *out_8851536651187644350) {
  F_fun(state,  dt, out_8851536651187644350);
}
void pose_h_4(double *state, double *unused, double *out_7492665059917478828) {
  h_4(state, unused, out_7492665059917478828);
}
void pose_H_4(double *state, double *unused, double *out_551349039793705221) {
  H_4(state, unused, out_551349039793705221);
}
void pose_h_10(double *state, double *unused, double *out_6008892163147424451) {
  h_10(state, unused, out_6008892163147424451);
}
void pose_H_10(double *state, double *unused, double *out_2003727754766761951) {
  H_10(state, unused, out_2003727754766761951);
}
void pose_h_13(double *state, double *unused, double *out_1957214797422680194) {
  h_13(state, unused, out_1957214797422680194);
}
void pose_H_13(double *state, double *unused, double *out_8161980248110406150) {
  H_13(state, unused, out_8161980248110406150);
}
void pose_h_14(double *state, double *unused, double *out_7138668061445931323) {
  h_14(state, unused, out_7138668061445931323);
}
void pose_H_14(double *state, double *unused, double *out_4514589896133189750) {
  H_14(state, unused, out_4514589896133189750);
}
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt) {
  predict(in_x, in_P, in_Q, dt);
}
}

const EKF pose = {
  .name = "pose",
  .kinds = { 4, 10, 13, 14 },
  .feature_kinds = {  },
  .f_fun = pose_f_fun,
  .F_fun = pose_F_fun,
  .err_fun = pose_err_fun,
  .inv_err_fun = pose_inv_err_fun,
  .H_mod_fun = pose_H_mod_fun,
  .predict = pose_predict,
  .hs = {
    { 4, pose_h_4 },
    { 10, pose_h_10 },
    { 13, pose_h_13 },
    { 14, pose_h_14 },
  },
  .Hs = {
    { 4, pose_H_4 },
    { 10, pose_H_10 },
    { 13, pose_H_13 },
    { 14, pose_H_14 },
  },
  .updates = {
    { 4, pose_update_4 },
    { 10, pose_update_10 },
    { 13, pose_update_13 },
    { 14, pose_update_14 },
  },
  .Hes = {
  },
  .sets = {
  },
  .extra_routines = {
  },
};

ekf_lib_init(pose)
