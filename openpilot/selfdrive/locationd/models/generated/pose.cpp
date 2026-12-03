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
void err_fun(double *nom_x, double *delta_x, double *out_4320987662340207166) {
   out_4320987662340207166[0] = delta_x[0] + nom_x[0];
   out_4320987662340207166[1] = delta_x[1] + nom_x[1];
   out_4320987662340207166[2] = delta_x[2] + nom_x[2];
   out_4320987662340207166[3] = delta_x[3] + nom_x[3];
   out_4320987662340207166[4] = delta_x[4] + nom_x[4];
   out_4320987662340207166[5] = delta_x[5] + nom_x[5];
   out_4320987662340207166[6] = delta_x[6] + nom_x[6];
   out_4320987662340207166[7] = delta_x[7] + nom_x[7];
   out_4320987662340207166[8] = delta_x[8] + nom_x[8];
   out_4320987662340207166[9] = delta_x[9] + nom_x[9];
   out_4320987662340207166[10] = delta_x[10] + nom_x[10];
   out_4320987662340207166[11] = delta_x[11] + nom_x[11];
   out_4320987662340207166[12] = delta_x[12] + nom_x[12];
   out_4320987662340207166[13] = delta_x[13] + nom_x[13];
   out_4320987662340207166[14] = delta_x[14] + nom_x[14];
   out_4320987662340207166[15] = delta_x[15] + nom_x[15];
   out_4320987662340207166[16] = delta_x[16] + nom_x[16];
   out_4320987662340207166[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_1065439559370965758) {
   out_1065439559370965758[0] = -nom_x[0] + true_x[0];
   out_1065439559370965758[1] = -nom_x[1] + true_x[1];
   out_1065439559370965758[2] = -nom_x[2] + true_x[2];
   out_1065439559370965758[3] = -nom_x[3] + true_x[3];
   out_1065439559370965758[4] = -nom_x[4] + true_x[4];
   out_1065439559370965758[5] = -nom_x[5] + true_x[5];
   out_1065439559370965758[6] = -nom_x[6] + true_x[6];
   out_1065439559370965758[7] = -nom_x[7] + true_x[7];
   out_1065439559370965758[8] = -nom_x[8] + true_x[8];
   out_1065439559370965758[9] = -nom_x[9] + true_x[9];
   out_1065439559370965758[10] = -nom_x[10] + true_x[10];
   out_1065439559370965758[11] = -nom_x[11] + true_x[11];
   out_1065439559370965758[12] = -nom_x[12] + true_x[12];
   out_1065439559370965758[13] = -nom_x[13] + true_x[13];
   out_1065439559370965758[14] = -nom_x[14] + true_x[14];
   out_1065439559370965758[15] = -nom_x[15] + true_x[15];
   out_1065439559370965758[16] = -nom_x[16] + true_x[16];
   out_1065439559370965758[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_6418326397125127219) {
   out_6418326397125127219[0] = 1.0;
   out_6418326397125127219[1] = 0.0;
   out_6418326397125127219[2] = 0.0;
   out_6418326397125127219[3] = 0.0;
   out_6418326397125127219[4] = 0.0;
   out_6418326397125127219[5] = 0.0;
   out_6418326397125127219[6] = 0.0;
   out_6418326397125127219[7] = 0.0;
   out_6418326397125127219[8] = 0.0;
   out_6418326397125127219[9] = 0.0;
   out_6418326397125127219[10] = 0.0;
   out_6418326397125127219[11] = 0.0;
   out_6418326397125127219[12] = 0.0;
   out_6418326397125127219[13] = 0.0;
   out_6418326397125127219[14] = 0.0;
   out_6418326397125127219[15] = 0.0;
   out_6418326397125127219[16] = 0.0;
   out_6418326397125127219[17] = 0.0;
   out_6418326397125127219[18] = 0.0;
   out_6418326397125127219[19] = 1.0;
   out_6418326397125127219[20] = 0.0;
   out_6418326397125127219[21] = 0.0;
   out_6418326397125127219[22] = 0.0;
   out_6418326397125127219[23] = 0.0;
   out_6418326397125127219[24] = 0.0;
   out_6418326397125127219[25] = 0.0;
   out_6418326397125127219[26] = 0.0;
   out_6418326397125127219[27] = 0.0;
   out_6418326397125127219[28] = 0.0;
   out_6418326397125127219[29] = 0.0;
   out_6418326397125127219[30] = 0.0;
   out_6418326397125127219[31] = 0.0;
   out_6418326397125127219[32] = 0.0;
   out_6418326397125127219[33] = 0.0;
   out_6418326397125127219[34] = 0.0;
   out_6418326397125127219[35] = 0.0;
   out_6418326397125127219[36] = 0.0;
   out_6418326397125127219[37] = 0.0;
   out_6418326397125127219[38] = 1.0;
   out_6418326397125127219[39] = 0.0;
   out_6418326397125127219[40] = 0.0;
   out_6418326397125127219[41] = 0.0;
   out_6418326397125127219[42] = 0.0;
   out_6418326397125127219[43] = 0.0;
   out_6418326397125127219[44] = 0.0;
   out_6418326397125127219[45] = 0.0;
   out_6418326397125127219[46] = 0.0;
   out_6418326397125127219[47] = 0.0;
   out_6418326397125127219[48] = 0.0;
   out_6418326397125127219[49] = 0.0;
   out_6418326397125127219[50] = 0.0;
   out_6418326397125127219[51] = 0.0;
   out_6418326397125127219[52] = 0.0;
   out_6418326397125127219[53] = 0.0;
   out_6418326397125127219[54] = 0.0;
   out_6418326397125127219[55] = 0.0;
   out_6418326397125127219[56] = 0.0;
   out_6418326397125127219[57] = 1.0;
   out_6418326397125127219[58] = 0.0;
   out_6418326397125127219[59] = 0.0;
   out_6418326397125127219[60] = 0.0;
   out_6418326397125127219[61] = 0.0;
   out_6418326397125127219[62] = 0.0;
   out_6418326397125127219[63] = 0.0;
   out_6418326397125127219[64] = 0.0;
   out_6418326397125127219[65] = 0.0;
   out_6418326397125127219[66] = 0.0;
   out_6418326397125127219[67] = 0.0;
   out_6418326397125127219[68] = 0.0;
   out_6418326397125127219[69] = 0.0;
   out_6418326397125127219[70] = 0.0;
   out_6418326397125127219[71] = 0.0;
   out_6418326397125127219[72] = 0.0;
   out_6418326397125127219[73] = 0.0;
   out_6418326397125127219[74] = 0.0;
   out_6418326397125127219[75] = 0.0;
   out_6418326397125127219[76] = 1.0;
   out_6418326397125127219[77] = 0.0;
   out_6418326397125127219[78] = 0.0;
   out_6418326397125127219[79] = 0.0;
   out_6418326397125127219[80] = 0.0;
   out_6418326397125127219[81] = 0.0;
   out_6418326397125127219[82] = 0.0;
   out_6418326397125127219[83] = 0.0;
   out_6418326397125127219[84] = 0.0;
   out_6418326397125127219[85] = 0.0;
   out_6418326397125127219[86] = 0.0;
   out_6418326397125127219[87] = 0.0;
   out_6418326397125127219[88] = 0.0;
   out_6418326397125127219[89] = 0.0;
   out_6418326397125127219[90] = 0.0;
   out_6418326397125127219[91] = 0.0;
   out_6418326397125127219[92] = 0.0;
   out_6418326397125127219[93] = 0.0;
   out_6418326397125127219[94] = 0.0;
   out_6418326397125127219[95] = 1.0;
   out_6418326397125127219[96] = 0.0;
   out_6418326397125127219[97] = 0.0;
   out_6418326397125127219[98] = 0.0;
   out_6418326397125127219[99] = 0.0;
   out_6418326397125127219[100] = 0.0;
   out_6418326397125127219[101] = 0.0;
   out_6418326397125127219[102] = 0.0;
   out_6418326397125127219[103] = 0.0;
   out_6418326397125127219[104] = 0.0;
   out_6418326397125127219[105] = 0.0;
   out_6418326397125127219[106] = 0.0;
   out_6418326397125127219[107] = 0.0;
   out_6418326397125127219[108] = 0.0;
   out_6418326397125127219[109] = 0.0;
   out_6418326397125127219[110] = 0.0;
   out_6418326397125127219[111] = 0.0;
   out_6418326397125127219[112] = 0.0;
   out_6418326397125127219[113] = 0.0;
   out_6418326397125127219[114] = 1.0;
   out_6418326397125127219[115] = 0.0;
   out_6418326397125127219[116] = 0.0;
   out_6418326397125127219[117] = 0.0;
   out_6418326397125127219[118] = 0.0;
   out_6418326397125127219[119] = 0.0;
   out_6418326397125127219[120] = 0.0;
   out_6418326397125127219[121] = 0.0;
   out_6418326397125127219[122] = 0.0;
   out_6418326397125127219[123] = 0.0;
   out_6418326397125127219[124] = 0.0;
   out_6418326397125127219[125] = 0.0;
   out_6418326397125127219[126] = 0.0;
   out_6418326397125127219[127] = 0.0;
   out_6418326397125127219[128] = 0.0;
   out_6418326397125127219[129] = 0.0;
   out_6418326397125127219[130] = 0.0;
   out_6418326397125127219[131] = 0.0;
   out_6418326397125127219[132] = 0.0;
   out_6418326397125127219[133] = 1.0;
   out_6418326397125127219[134] = 0.0;
   out_6418326397125127219[135] = 0.0;
   out_6418326397125127219[136] = 0.0;
   out_6418326397125127219[137] = 0.0;
   out_6418326397125127219[138] = 0.0;
   out_6418326397125127219[139] = 0.0;
   out_6418326397125127219[140] = 0.0;
   out_6418326397125127219[141] = 0.0;
   out_6418326397125127219[142] = 0.0;
   out_6418326397125127219[143] = 0.0;
   out_6418326397125127219[144] = 0.0;
   out_6418326397125127219[145] = 0.0;
   out_6418326397125127219[146] = 0.0;
   out_6418326397125127219[147] = 0.0;
   out_6418326397125127219[148] = 0.0;
   out_6418326397125127219[149] = 0.0;
   out_6418326397125127219[150] = 0.0;
   out_6418326397125127219[151] = 0.0;
   out_6418326397125127219[152] = 1.0;
   out_6418326397125127219[153] = 0.0;
   out_6418326397125127219[154] = 0.0;
   out_6418326397125127219[155] = 0.0;
   out_6418326397125127219[156] = 0.0;
   out_6418326397125127219[157] = 0.0;
   out_6418326397125127219[158] = 0.0;
   out_6418326397125127219[159] = 0.0;
   out_6418326397125127219[160] = 0.0;
   out_6418326397125127219[161] = 0.0;
   out_6418326397125127219[162] = 0.0;
   out_6418326397125127219[163] = 0.0;
   out_6418326397125127219[164] = 0.0;
   out_6418326397125127219[165] = 0.0;
   out_6418326397125127219[166] = 0.0;
   out_6418326397125127219[167] = 0.0;
   out_6418326397125127219[168] = 0.0;
   out_6418326397125127219[169] = 0.0;
   out_6418326397125127219[170] = 0.0;
   out_6418326397125127219[171] = 1.0;
   out_6418326397125127219[172] = 0.0;
   out_6418326397125127219[173] = 0.0;
   out_6418326397125127219[174] = 0.0;
   out_6418326397125127219[175] = 0.0;
   out_6418326397125127219[176] = 0.0;
   out_6418326397125127219[177] = 0.0;
   out_6418326397125127219[178] = 0.0;
   out_6418326397125127219[179] = 0.0;
   out_6418326397125127219[180] = 0.0;
   out_6418326397125127219[181] = 0.0;
   out_6418326397125127219[182] = 0.0;
   out_6418326397125127219[183] = 0.0;
   out_6418326397125127219[184] = 0.0;
   out_6418326397125127219[185] = 0.0;
   out_6418326397125127219[186] = 0.0;
   out_6418326397125127219[187] = 0.0;
   out_6418326397125127219[188] = 0.0;
   out_6418326397125127219[189] = 0.0;
   out_6418326397125127219[190] = 1.0;
   out_6418326397125127219[191] = 0.0;
   out_6418326397125127219[192] = 0.0;
   out_6418326397125127219[193] = 0.0;
   out_6418326397125127219[194] = 0.0;
   out_6418326397125127219[195] = 0.0;
   out_6418326397125127219[196] = 0.0;
   out_6418326397125127219[197] = 0.0;
   out_6418326397125127219[198] = 0.0;
   out_6418326397125127219[199] = 0.0;
   out_6418326397125127219[200] = 0.0;
   out_6418326397125127219[201] = 0.0;
   out_6418326397125127219[202] = 0.0;
   out_6418326397125127219[203] = 0.0;
   out_6418326397125127219[204] = 0.0;
   out_6418326397125127219[205] = 0.0;
   out_6418326397125127219[206] = 0.0;
   out_6418326397125127219[207] = 0.0;
   out_6418326397125127219[208] = 0.0;
   out_6418326397125127219[209] = 1.0;
   out_6418326397125127219[210] = 0.0;
   out_6418326397125127219[211] = 0.0;
   out_6418326397125127219[212] = 0.0;
   out_6418326397125127219[213] = 0.0;
   out_6418326397125127219[214] = 0.0;
   out_6418326397125127219[215] = 0.0;
   out_6418326397125127219[216] = 0.0;
   out_6418326397125127219[217] = 0.0;
   out_6418326397125127219[218] = 0.0;
   out_6418326397125127219[219] = 0.0;
   out_6418326397125127219[220] = 0.0;
   out_6418326397125127219[221] = 0.0;
   out_6418326397125127219[222] = 0.0;
   out_6418326397125127219[223] = 0.0;
   out_6418326397125127219[224] = 0.0;
   out_6418326397125127219[225] = 0.0;
   out_6418326397125127219[226] = 0.0;
   out_6418326397125127219[227] = 0.0;
   out_6418326397125127219[228] = 1.0;
   out_6418326397125127219[229] = 0.0;
   out_6418326397125127219[230] = 0.0;
   out_6418326397125127219[231] = 0.0;
   out_6418326397125127219[232] = 0.0;
   out_6418326397125127219[233] = 0.0;
   out_6418326397125127219[234] = 0.0;
   out_6418326397125127219[235] = 0.0;
   out_6418326397125127219[236] = 0.0;
   out_6418326397125127219[237] = 0.0;
   out_6418326397125127219[238] = 0.0;
   out_6418326397125127219[239] = 0.0;
   out_6418326397125127219[240] = 0.0;
   out_6418326397125127219[241] = 0.0;
   out_6418326397125127219[242] = 0.0;
   out_6418326397125127219[243] = 0.0;
   out_6418326397125127219[244] = 0.0;
   out_6418326397125127219[245] = 0.0;
   out_6418326397125127219[246] = 0.0;
   out_6418326397125127219[247] = 1.0;
   out_6418326397125127219[248] = 0.0;
   out_6418326397125127219[249] = 0.0;
   out_6418326397125127219[250] = 0.0;
   out_6418326397125127219[251] = 0.0;
   out_6418326397125127219[252] = 0.0;
   out_6418326397125127219[253] = 0.0;
   out_6418326397125127219[254] = 0.0;
   out_6418326397125127219[255] = 0.0;
   out_6418326397125127219[256] = 0.0;
   out_6418326397125127219[257] = 0.0;
   out_6418326397125127219[258] = 0.0;
   out_6418326397125127219[259] = 0.0;
   out_6418326397125127219[260] = 0.0;
   out_6418326397125127219[261] = 0.0;
   out_6418326397125127219[262] = 0.0;
   out_6418326397125127219[263] = 0.0;
   out_6418326397125127219[264] = 0.0;
   out_6418326397125127219[265] = 0.0;
   out_6418326397125127219[266] = 1.0;
   out_6418326397125127219[267] = 0.0;
   out_6418326397125127219[268] = 0.0;
   out_6418326397125127219[269] = 0.0;
   out_6418326397125127219[270] = 0.0;
   out_6418326397125127219[271] = 0.0;
   out_6418326397125127219[272] = 0.0;
   out_6418326397125127219[273] = 0.0;
   out_6418326397125127219[274] = 0.0;
   out_6418326397125127219[275] = 0.0;
   out_6418326397125127219[276] = 0.0;
   out_6418326397125127219[277] = 0.0;
   out_6418326397125127219[278] = 0.0;
   out_6418326397125127219[279] = 0.0;
   out_6418326397125127219[280] = 0.0;
   out_6418326397125127219[281] = 0.0;
   out_6418326397125127219[282] = 0.0;
   out_6418326397125127219[283] = 0.0;
   out_6418326397125127219[284] = 0.0;
   out_6418326397125127219[285] = 1.0;
   out_6418326397125127219[286] = 0.0;
   out_6418326397125127219[287] = 0.0;
   out_6418326397125127219[288] = 0.0;
   out_6418326397125127219[289] = 0.0;
   out_6418326397125127219[290] = 0.0;
   out_6418326397125127219[291] = 0.0;
   out_6418326397125127219[292] = 0.0;
   out_6418326397125127219[293] = 0.0;
   out_6418326397125127219[294] = 0.0;
   out_6418326397125127219[295] = 0.0;
   out_6418326397125127219[296] = 0.0;
   out_6418326397125127219[297] = 0.0;
   out_6418326397125127219[298] = 0.0;
   out_6418326397125127219[299] = 0.0;
   out_6418326397125127219[300] = 0.0;
   out_6418326397125127219[301] = 0.0;
   out_6418326397125127219[302] = 0.0;
   out_6418326397125127219[303] = 0.0;
   out_6418326397125127219[304] = 1.0;
   out_6418326397125127219[305] = 0.0;
   out_6418326397125127219[306] = 0.0;
   out_6418326397125127219[307] = 0.0;
   out_6418326397125127219[308] = 0.0;
   out_6418326397125127219[309] = 0.0;
   out_6418326397125127219[310] = 0.0;
   out_6418326397125127219[311] = 0.0;
   out_6418326397125127219[312] = 0.0;
   out_6418326397125127219[313] = 0.0;
   out_6418326397125127219[314] = 0.0;
   out_6418326397125127219[315] = 0.0;
   out_6418326397125127219[316] = 0.0;
   out_6418326397125127219[317] = 0.0;
   out_6418326397125127219[318] = 0.0;
   out_6418326397125127219[319] = 0.0;
   out_6418326397125127219[320] = 0.0;
   out_6418326397125127219[321] = 0.0;
   out_6418326397125127219[322] = 0.0;
   out_6418326397125127219[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_2816120773590946091) {
   out_2816120773590946091[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_2816120773590946091[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_2816120773590946091[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_2816120773590946091[3] = dt*state[12] + state[3];
   out_2816120773590946091[4] = dt*state[13] + state[4];
   out_2816120773590946091[5] = dt*state[14] + state[5];
   out_2816120773590946091[6] = state[6];
   out_2816120773590946091[7] = state[7];
   out_2816120773590946091[8] = state[8];
   out_2816120773590946091[9] = state[9];
   out_2816120773590946091[10] = state[10];
   out_2816120773590946091[11] = state[11];
   out_2816120773590946091[12] = state[12];
   out_2816120773590946091[13] = state[13];
   out_2816120773590946091[14] = state[14];
   out_2816120773590946091[15] = state[15];
   out_2816120773590946091[16] = state[16];
   out_2816120773590946091[17] = state[17];
}
void F_fun(double *state, double dt, double *out_5629121875171356024) {
   out_5629121875171356024[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5629121875171356024[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5629121875171356024[2] = 0;
   out_5629121875171356024[3] = 0;
   out_5629121875171356024[4] = 0;
   out_5629121875171356024[5] = 0;
   out_5629121875171356024[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5629121875171356024[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5629121875171356024[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_5629121875171356024[9] = 0;
   out_5629121875171356024[10] = 0;
   out_5629121875171356024[11] = 0;
   out_5629121875171356024[12] = 0;
   out_5629121875171356024[13] = 0;
   out_5629121875171356024[14] = 0;
   out_5629121875171356024[15] = 0;
   out_5629121875171356024[16] = 0;
   out_5629121875171356024[17] = 0;
   out_5629121875171356024[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5629121875171356024[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5629121875171356024[20] = 0;
   out_5629121875171356024[21] = 0;
   out_5629121875171356024[22] = 0;
   out_5629121875171356024[23] = 0;
   out_5629121875171356024[24] = 0;
   out_5629121875171356024[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5629121875171356024[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_5629121875171356024[27] = 0;
   out_5629121875171356024[28] = 0;
   out_5629121875171356024[29] = 0;
   out_5629121875171356024[30] = 0;
   out_5629121875171356024[31] = 0;
   out_5629121875171356024[32] = 0;
   out_5629121875171356024[33] = 0;
   out_5629121875171356024[34] = 0;
   out_5629121875171356024[35] = 0;
   out_5629121875171356024[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5629121875171356024[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5629121875171356024[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5629121875171356024[39] = 0;
   out_5629121875171356024[40] = 0;
   out_5629121875171356024[41] = 0;
   out_5629121875171356024[42] = 0;
   out_5629121875171356024[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5629121875171356024[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_5629121875171356024[45] = 0;
   out_5629121875171356024[46] = 0;
   out_5629121875171356024[47] = 0;
   out_5629121875171356024[48] = 0;
   out_5629121875171356024[49] = 0;
   out_5629121875171356024[50] = 0;
   out_5629121875171356024[51] = 0;
   out_5629121875171356024[52] = 0;
   out_5629121875171356024[53] = 0;
   out_5629121875171356024[54] = 0;
   out_5629121875171356024[55] = 0;
   out_5629121875171356024[56] = 0;
   out_5629121875171356024[57] = 1;
   out_5629121875171356024[58] = 0;
   out_5629121875171356024[59] = 0;
   out_5629121875171356024[60] = 0;
   out_5629121875171356024[61] = 0;
   out_5629121875171356024[62] = 0;
   out_5629121875171356024[63] = 0;
   out_5629121875171356024[64] = 0;
   out_5629121875171356024[65] = 0;
   out_5629121875171356024[66] = dt;
   out_5629121875171356024[67] = 0;
   out_5629121875171356024[68] = 0;
   out_5629121875171356024[69] = 0;
   out_5629121875171356024[70] = 0;
   out_5629121875171356024[71] = 0;
   out_5629121875171356024[72] = 0;
   out_5629121875171356024[73] = 0;
   out_5629121875171356024[74] = 0;
   out_5629121875171356024[75] = 0;
   out_5629121875171356024[76] = 1;
   out_5629121875171356024[77] = 0;
   out_5629121875171356024[78] = 0;
   out_5629121875171356024[79] = 0;
   out_5629121875171356024[80] = 0;
   out_5629121875171356024[81] = 0;
   out_5629121875171356024[82] = 0;
   out_5629121875171356024[83] = 0;
   out_5629121875171356024[84] = 0;
   out_5629121875171356024[85] = dt;
   out_5629121875171356024[86] = 0;
   out_5629121875171356024[87] = 0;
   out_5629121875171356024[88] = 0;
   out_5629121875171356024[89] = 0;
   out_5629121875171356024[90] = 0;
   out_5629121875171356024[91] = 0;
   out_5629121875171356024[92] = 0;
   out_5629121875171356024[93] = 0;
   out_5629121875171356024[94] = 0;
   out_5629121875171356024[95] = 1;
   out_5629121875171356024[96] = 0;
   out_5629121875171356024[97] = 0;
   out_5629121875171356024[98] = 0;
   out_5629121875171356024[99] = 0;
   out_5629121875171356024[100] = 0;
   out_5629121875171356024[101] = 0;
   out_5629121875171356024[102] = 0;
   out_5629121875171356024[103] = 0;
   out_5629121875171356024[104] = dt;
   out_5629121875171356024[105] = 0;
   out_5629121875171356024[106] = 0;
   out_5629121875171356024[107] = 0;
   out_5629121875171356024[108] = 0;
   out_5629121875171356024[109] = 0;
   out_5629121875171356024[110] = 0;
   out_5629121875171356024[111] = 0;
   out_5629121875171356024[112] = 0;
   out_5629121875171356024[113] = 0;
   out_5629121875171356024[114] = 1;
   out_5629121875171356024[115] = 0;
   out_5629121875171356024[116] = 0;
   out_5629121875171356024[117] = 0;
   out_5629121875171356024[118] = 0;
   out_5629121875171356024[119] = 0;
   out_5629121875171356024[120] = 0;
   out_5629121875171356024[121] = 0;
   out_5629121875171356024[122] = 0;
   out_5629121875171356024[123] = 0;
   out_5629121875171356024[124] = 0;
   out_5629121875171356024[125] = 0;
   out_5629121875171356024[126] = 0;
   out_5629121875171356024[127] = 0;
   out_5629121875171356024[128] = 0;
   out_5629121875171356024[129] = 0;
   out_5629121875171356024[130] = 0;
   out_5629121875171356024[131] = 0;
   out_5629121875171356024[132] = 0;
   out_5629121875171356024[133] = 1;
   out_5629121875171356024[134] = 0;
   out_5629121875171356024[135] = 0;
   out_5629121875171356024[136] = 0;
   out_5629121875171356024[137] = 0;
   out_5629121875171356024[138] = 0;
   out_5629121875171356024[139] = 0;
   out_5629121875171356024[140] = 0;
   out_5629121875171356024[141] = 0;
   out_5629121875171356024[142] = 0;
   out_5629121875171356024[143] = 0;
   out_5629121875171356024[144] = 0;
   out_5629121875171356024[145] = 0;
   out_5629121875171356024[146] = 0;
   out_5629121875171356024[147] = 0;
   out_5629121875171356024[148] = 0;
   out_5629121875171356024[149] = 0;
   out_5629121875171356024[150] = 0;
   out_5629121875171356024[151] = 0;
   out_5629121875171356024[152] = 1;
   out_5629121875171356024[153] = 0;
   out_5629121875171356024[154] = 0;
   out_5629121875171356024[155] = 0;
   out_5629121875171356024[156] = 0;
   out_5629121875171356024[157] = 0;
   out_5629121875171356024[158] = 0;
   out_5629121875171356024[159] = 0;
   out_5629121875171356024[160] = 0;
   out_5629121875171356024[161] = 0;
   out_5629121875171356024[162] = 0;
   out_5629121875171356024[163] = 0;
   out_5629121875171356024[164] = 0;
   out_5629121875171356024[165] = 0;
   out_5629121875171356024[166] = 0;
   out_5629121875171356024[167] = 0;
   out_5629121875171356024[168] = 0;
   out_5629121875171356024[169] = 0;
   out_5629121875171356024[170] = 0;
   out_5629121875171356024[171] = 1;
   out_5629121875171356024[172] = 0;
   out_5629121875171356024[173] = 0;
   out_5629121875171356024[174] = 0;
   out_5629121875171356024[175] = 0;
   out_5629121875171356024[176] = 0;
   out_5629121875171356024[177] = 0;
   out_5629121875171356024[178] = 0;
   out_5629121875171356024[179] = 0;
   out_5629121875171356024[180] = 0;
   out_5629121875171356024[181] = 0;
   out_5629121875171356024[182] = 0;
   out_5629121875171356024[183] = 0;
   out_5629121875171356024[184] = 0;
   out_5629121875171356024[185] = 0;
   out_5629121875171356024[186] = 0;
   out_5629121875171356024[187] = 0;
   out_5629121875171356024[188] = 0;
   out_5629121875171356024[189] = 0;
   out_5629121875171356024[190] = 1;
   out_5629121875171356024[191] = 0;
   out_5629121875171356024[192] = 0;
   out_5629121875171356024[193] = 0;
   out_5629121875171356024[194] = 0;
   out_5629121875171356024[195] = 0;
   out_5629121875171356024[196] = 0;
   out_5629121875171356024[197] = 0;
   out_5629121875171356024[198] = 0;
   out_5629121875171356024[199] = 0;
   out_5629121875171356024[200] = 0;
   out_5629121875171356024[201] = 0;
   out_5629121875171356024[202] = 0;
   out_5629121875171356024[203] = 0;
   out_5629121875171356024[204] = 0;
   out_5629121875171356024[205] = 0;
   out_5629121875171356024[206] = 0;
   out_5629121875171356024[207] = 0;
   out_5629121875171356024[208] = 0;
   out_5629121875171356024[209] = 1;
   out_5629121875171356024[210] = 0;
   out_5629121875171356024[211] = 0;
   out_5629121875171356024[212] = 0;
   out_5629121875171356024[213] = 0;
   out_5629121875171356024[214] = 0;
   out_5629121875171356024[215] = 0;
   out_5629121875171356024[216] = 0;
   out_5629121875171356024[217] = 0;
   out_5629121875171356024[218] = 0;
   out_5629121875171356024[219] = 0;
   out_5629121875171356024[220] = 0;
   out_5629121875171356024[221] = 0;
   out_5629121875171356024[222] = 0;
   out_5629121875171356024[223] = 0;
   out_5629121875171356024[224] = 0;
   out_5629121875171356024[225] = 0;
   out_5629121875171356024[226] = 0;
   out_5629121875171356024[227] = 0;
   out_5629121875171356024[228] = 1;
   out_5629121875171356024[229] = 0;
   out_5629121875171356024[230] = 0;
   out_5629121875171356024[231] = 0;
   out_5629121875171356024[232] = 0;
   out_5629121875171356024[233] = 0;
   out_5629121875171356024[234] = 0;
   out_5629121875171356024[235] = 0;
   out_5629121875171356024[236] = 0;
   out_5629121875171356024[237] = 0;
   out_5629121875171356024[238] = 0;
   out_5629121875171356024[239] = 0;
   out_5629121875171356024[240] = 0;
   out_5629121875171356024[241] = 0;
   out_5629121875171356024[242] = 0;
   out_5629121875171356024[243] = 0;
   out_5629121875171356024[244] = 0;
   out_5629121875171356024[245] = 0;
   out_5629121875171356024[246] = 0;
   out_5629121875171356024[247] = 1;
   out_5629121875171356024[248] = 0;
   out_5629121875171356024[249] = 0;
   out_5629121875171356024[250] = 0;
   out_5629121875171356024[251] = 0;
   out_5629121875171356024[252] = 0;
   out_5629121875171356024[253] = 0;
   out_5629121875171356024[254] = 0;
   out_5629121875171356024[255] = 0;
   out_5629121875171356024[256] = 0;
   out_5629121875171356024[257] = 0;
   out_5629121875171356024[258] = 0;
   out_5629121875171356024[259] = 0;
   out_5629121875171356024[260] = 0;
   out_5629121875171356024[261] = 0;
   out_5629121875171356024[262] = 0;
   out_5629121875171356024[263] = 0;
   out_5629121875171356024[264] = 0;
   out_5629121875171356024[265] = 0;
   out_5629121875171356024[266] = 1;
   out_5629121875171356024[267] = 0;
   out_5629121875171356024[268] = 0;
   out_5629121875171356024[269] = 0;
   out_5629121875171356024[270] = 0;
   out_5629121875171356024[271] = 0;
   out_5629121875171356024[272] = 0;
   out_5629121875171356024[273] = 0;
   out_5629121875171356024[274] = 0;
   out_5629121875171356024[275] = 0;
   out_5629121875171356024[276] = 0;
   out_5629121875171356024[277] = 0;
   out_5629121875171356024[278] = 0;
   out_5629121875171356024[279] = 0;
   out_5629121875171356024[280] = 0;
   out_5629121875171356024[281] = 0;
   out_5629121875171356024[282] = 0;
   out_5629121875171356024[283] = 0;
   out_5629121875171356024[284] = 0;
   out_5629121875171356024[285] = 1;
   out_5629121875171356024[286] = 0;
   out_5629121875171356024[287] = 0;
   out_5629121875171356024[288] = 0;
   out_5629121875171356024[289] = 0;
   out_5629121875171356024[290] = 0;
   out_5629121875171356024[291] = 0;
   out_5629121875171356024[292] = 0;
   out_5629121875171356024[293] = 0;
   out_5629121875171356024[294] = 0;
   out_5629121875171356024[295] = 0;
   out_5629121875171356024[296] = 0;
   out_5629121875171356024[297] = 0;
   out_5629121875171356024[298] = 0;
   out_5629121875171356024[299] = 0;
   out_5629121875171356024[300] = 0;
   out_5629121875171356024[301] = 0;
   out_5629121875171356024[302] = 0;
   out_5629121875171356024[303] = 0;
   out_5629121875171356024[304] = 1;
   out_5629121875171356024[305] = 0;
   out_5629121875171356024[306] = 0;
   out_5629121875171356024[307] = 0;
   out_5629121875171356024[308] = 0;
   out_5629121875171356024[309] = 0;
   out_5629121875171356024[310] = 0;
   out_5629121875171356024[311] = 0;
   out_5629121875171356024[312] = 0;
   out_5629121875171356024[313] = 0;
   out_5629121875171356024[314] = 0;
   out_5629121875171356024[315] = 0;
   out_5629121875171356024[316] = 0;
   out_5629121875171356024[317] = 0;
   out_5629121875171356024[318] = 0;
   out_5629121875171356024[319] = 0;
   out_5629121875171356024[320] = 0;
   out_5629121875171356024[321] = 0;
   out_5629121875171356024[322] = 0;
   out_5629121875171356024[323] = 1;
}
void h_4(double *state, double *unused, double *out_7470514158210035363) {
   out_7470514158210035363[0] = state[6] + state[9];
   out_7470514158210035363[1] = state[7] + state[10];
   out_7470514158210035363[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_2447401617416026467) {
   out_2447401617416026467[0] = 0;
   out_2447401617416026467[1] = 0;
   out_2447401617416026467[2] = 0;
   out_2447401617416026467[3] = 0;
   out_2447401617416026467[4] = 0;
   out_2447401617416026467[5] = 0;
   out_2447401617416026467[6] = 1;
   out_2447401617416026467[7] = 0;
   out_2447401617416026467[8] = 0;
   out_2447401617416026467[9] = 1;
   out_2447401617416026467[10] = 0;
   out_2447401617416026467[11] = 0;
   out_2447401617416026467[12] = 0;
   out_2447401617416026467[13] = 0;
   out_2447401617416026467[14] = 0;
   out_2447401617416026467[15] = 0;
   out_2447401617416026467[16] = 0;
   out_2447401617416026467[17] = 0;
   out_2447401617416026467[18] = 0;
   out_2447401617416026467[19] = 0;
   out_2447401617416026467[20] = 0;
   out_2447401617416026467[21] = 0;
   out_2447401617416026467[22] = 0;
   out_2447401617416026467[23] = 0;
   out_2447401617416026467[24] = 0;
   out_2447401617416026467[25] = 1;
   out_2447401617416026467[26] = 0;
   out_2447401617416026467[27] = 0;
   out_2447401617416026467[28] = 1;
   out_2447401617416026467[29] = 0;
   out_2447401617416026467[30] = 0;
   out_2447401617416026467[31] = 0;
   out_2447401617416026467[32] = 0;
   out_2447401617416026467[33] = 0;
   out_2447401617416026467[34] = 0;
   out_2447401617416026467[35] = 0;
   out_2447401617416026467[36] = 0;
   out_2447401617416026467[37] = 0;
   out_2447401617416026467[38] = 0;
   out_2447401617416026467[39] = 0;
   out_2447401617416026467[40] = 0;
   out_2447401617416026467[41] = 0;
   out_2447401617416026467[42] = 0;
   out_2447401617416026467[43] = 0;
   out_2447401617416026467[44] = 1;
   out_2447401617416026467[45] = 0;
   out_2447401617416026467[46] = 0;
   out_2447401617416026467[47] = 1;
   out_2447401617416026467[48] = 0;
   out_2447401617416026467[49] = 0;
   out_2447401617416026467[50] = 0;
   out_2447401617416026467[51] = 0;
   out_2447401617416026467[52] = 0;
   out_2447401617416026467[53] = 0;
}
void h_10(double *state, double *unused, double *out_8680450913485215545) {
   out_8680450913485215545[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_8680450913485215545[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_8680450913485215545[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_7860514953881531429) {
   out_7860514953881531429[0] = 0;
   out_7860514953881531429[1] = 9.8100000000000005*cos(state[1]);
   out_7860514953881531429[2] = 0;
   out_7860514953881531429[3] = 0;
   out_7860514953881531429[4] = -state[8];
   out_7860514953881531429[5] = state[7];
   out_7860514953881531429[6] = 0;
   out_7860514953881531429[7] = state[5];
   out_7860514953881531429[8] = -state[4];
   out_7860514953881531429[9] = 0;
   out_7860514953881531429[10] = 0;
   out_7860514953881531429[11] = 0;
   out_7860514953881531429[12] = 1;
   out_7860514953881531429[13] = 0;
   out_7860514953881531429[14] = 0;
   out_7860514953881531429[15] = 1;
   out_7860514953881531429[16] = 0;
   out_7860514953881531429[17] = 0;
   out_7860514953881531429[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_7860514953881531429[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_7860514953881531429[20] = 0;
   out_7860514953881531429[21] = state[8];
   out_7860514953881531429[22] = 0;
   out_7860514953881531429[23] = -state[6];
   out_7860514953881531429[24] = -state[5];
   out_7860514953881531429[25] = 0;
   out_7860514953881531429[26] = state[3];
   out_7860514953881531429[27] = 0;
   out_7860514953881531429[28] = 0;
   out_7860514953881531429[29] = 0;
   out_7860514953881531429[30] = 0;
   out_7860514953881531429[31] = 1;
   out_7860514953881531429[32] = 0;
   out_7860514953881531429[33] = 0;
   out_7860514953881531429[34] = 1;
   out_7860514953881531429[35] = 0;
   out_7860514953881531429[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_7860514953881531429[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_7860514953881531429[38] = 0;
   out_7860514953881531429[39] = -state[7];
   out_7860514953881531429[40] = state[6];
   out_7860514953881531429[41] = 0;
   out_7860514953881531429[42] = state[4];
   out_7860514953881531429[43] = -state[3];
   out_7860514953881531429[44] = 0;
   out_7860514953881531429[45] = 0;
   out_7860514953881531429[46] = 0;
   out_7860514953881531429[47] = 0;
   out_7860514953881531429[48] = 0;
   out_7860514953881531429[49] = 0;
   out_7860514953881531429[50] = 1;
   out_7860514953881531429[51] = 0;
   out_7860514953881531429[52] = 0;
   out_7860514953881531429[53] = 1;
}
void h_13(double *state, double *unused, double *out_9067528420830316117) {
   out_9067528420830316117[0] = state[3];
   out_9067528420830316117[1] = state[4];
   out_9067528420830316117[2] = state[5];
}
void H_13(double *state, double *unused, double *out_764872207916306334) {
   out_764872207916306334[0] = 0;
   out_764872207916306334[1] = 0;
   out_764872207916306334[2] = 0;
   out_764872207916306334[3] = 1;
   out_764872207916306334[4] = 0;
   out_764872207916306334[5] = 0;
   out_764872207916306334[6] = 0;
   out_764872207916306334[7] = 0;
   out_764872207916306334[8] = 0;
   out_764872207916306334[9] = 0;
   out_764872207916306334[10] = 0;
   out_764872207916306334[11] = 0;
   out_764872207916306334[12] = 0;
   out_764872207916306334[13] = 0;
   out_764872207916306334[14] = 0;
   out_764872207916306334[15] = 0;
   out_764872207916306334[16] = 0;
   out_764872207916306334[17] = 0;
   out_764872207916306334[18] = 0;
   out_764872207916306334[19] = 0;
   out_764872207916306334[20] = 0;
   out_764872207916306334[21] = 0;
   out_764872207916306334[22] = 1;
   out_764872207916306334[23] = 0;
   out_764872207916306334[24] = 0;
   out_764872207916306334[25] = 0;
   out_764872207916306334[26] = 0;
   out_764872207916306334[27] = 0;
   out_764872207916306334[28] = 0;
   out_764872207916306334[29] = 0;
   out_764872207916306334[30] = 0;
   out_764872207916306334[31] = 0;
   out_764872207916306334[32] = 0;
   out_764872207916306334[33] = 0;
   out_764872207916306334[34] = 0;
   out_764872207916306334[35] = 0;
   out_764872207916306334[36] = 0;
   out_764872207916306334[37] = 0;
   out_764872207916306334[38] = 0;
   out_764872207916306334[39] = 0;
   out_764872207916306334[40] = 0;
   out_764872207916306334[41] = 1;
   out_764872207916306334[42] = 0;
   out_764872207916306334[43] = 0;
   out_764872207916306334[44] = 0;
   out_764872207916306334[45] = 0;
   out_764872207916306334[46] = 0;
   out_764872207916306334[47] = 0;
   out_764872207916306334[48] = 0;
   out_764872207916306334[49] = 0;
   out_764872207916306334[50] = 0;
   out_764872207916306334[51] = 0;
   out_764872207916306334[52] = 0;
   out_764872207916306334[53] = 0;
}
void h_14(double *state, double *unused, double *out_3639972959308839950) {
   out_3639972959308839950[0] = state[6];
   out_3639972959308839950[1] = state[7];
   out_3639972959308839950[2] = state[8];
}
void H_14(double *state, double *unused, double *out_1515839238923458062) {
   out_1515839238923458062[0] = 0;
   out_1515839238923458062[1] = 0;
   out_1515839238923458062[2] = 0;
   out_1515839238923458062[3] = 0;
   out_1515839238923458062[4] = 0;
   out_1515839238923458062[5] = 0;
   out_1515839238923458062[6] = 1;
   out_1515839238923458062[7] = 0;
   out_1515839238923458062[8] = 0;
   out_1515839238923458062[9] = 0;
   out_1515839238923458062[10] = 0;
   out_1515839238923458062[11] = 0;
   out_1515839238923458062[12] = 0;
   out_1515839238923458062[13] = 0;
   out_1515839238923458062[14] = 0;
   out_1515839238923458062[15] = 0;
   out_1515839238923458062[16] = 0;
   out_1515839238923458062[17] = 0;
   out_1515839238923458062[18] = 0;
   out_1515839238923458062[19] = 0;
   out_1515839238923458062[20] = 0;
   out_1515839238923458062[21] = 0;
   out_1515839238923458062[22] = 0;
   out_1515839238923458062[23] = 0;
   out_1515839238923458062[24] = 0;
   out_1515839238923458062[25] = 1;
   out_1515839238923458062[26] = 0;
   out_1515839238923458062[27] = 0;
   out_1515839238923458062[28] = 0;
   out_1515839238923458062[29] = 0;
   out_1515839238923458062[30] = 0;
   out_1515839238923458062[31] = 0;
   out_1515839238923458062[32] = 0;
   out_1515839238923458062[33] = 0;
   out_1515839238923458062[34] = 0;
   out_1515839238923458062[35] = 0;
   out_1515839238923458062[36] = 0;
   out_1515839238923458062[37] = 0;
   out_1515839238923458062[38] = 0;
   out_1515839238923458062[39] = 0;
   out_1515839238923458062[40] = 0;
   out_1515839238923458062[41] = 0;
   out_1515839238923458062[42] = 0;
   out_1515839238923458062[43] = 0;
   out_1515839238923458062[44] = 1;
   out_1515839238923458062[45] = 0;
   out_1515839238923458062[46] = 0;
   out_1515839238923458062[47] = 0;
   out_1515839238923458062[48] = 0;
   out_1515839238923458062[49] = 0;
   out_1515839238923458062[50] = 0;
   out_1515839238923458062[51] = 0;
   out_1515839238923458062[52] = 0;
   out_1515839238923458062[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_4320987662340207166) {
  err_fun(nom_x, delta_x, out_4320987662340207166);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1065439559370965758) {
  inv_err_fun(nom_x, true_x, out_1065439559370965758);
}
void pose_H_mod_fun(double *state, double *out_6418326397125127219) {
  H_mod_fun(state, out_6418326397125127219);
}
void pose_f_fun(double *state, double dt, double *out_2816120773590946091) {
  f_fun(state,  dt, out_2816120773590946091);
}
void pose_F_fun(double *state, double dt, double *out_5629121875171356024) {
  F_fun(state,  dt, out_5629121875171356024);
}
void pose_h_4(double *state, double *unused, double *out_7470514158210035363) {
  h_4(state, unused, out_7470514158210035363);
}
void pose_H_4(double *state, double *unused, double *out_2447401617416026467) {
  H_4(state, unused, out_2447401617416026467);
}
void pose_h_10(double *state, double *unused, double *out_8680450913485215545) {
  h_10(state, unused, out_8680450913485215545);
}
void pose_H_10(double *state, double *unused, double *out_7860514953881531429) {
  H_10(state, unused, out_7860514953881531429);
}
void pose_h_13(double *state, double *unused, double *out_9067528420830316117) {
  h_13(state, unused, out_9067528420830316117);
}
void pose_H_13(double *state, double *unused, double *out_764872207916306334) {
  H_13(state, unused, out_764872207916306334);
}
void pose_h_14(double *state, double *unused, double *out_3639972959308839950) {
  h_14(state, unused, out_3639972959308839950);
}
void pose_H_14(double *state, double *unused, double *out_1515839238923458062) {
  H_14(state, unused, out_1515839238923458062);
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
