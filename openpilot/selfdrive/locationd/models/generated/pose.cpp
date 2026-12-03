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
void err_fun(double *nom_x, double *delta_x, double *out_2733090674691635033) {
   out_2733090674691635033[0] = delta_x[0] + nom_x[0];
   out_2733090674691635033[1] = delta_x[1] + nom_x[1];
   out_2733090674691635033[2] = delta_x[2] + nom_x[2];
   out_2733090674691635033[3] = delta_x[3] + nom_x[3];
   out_2733090674691635033[4] = delta_x[4] + nom_x[4];
   out_2733090674691635033[5] = delta_x[5] + nom_x[5];
   out_2733090674691635033[6] = delta_x[6] + nom_x[6];
   out_2733090674691635033[7] = delta_x[7] + nom_x[7];
   out_2733090674691635033[8] = delta_x[8] + nom_x[8];
   out_2733090674691635033[9] = delta_x[9] + nom_x[9];
   out_2733090674691635033[10] = delta_x[10] + nom_x[10];
   out_2733090674691635033[11] = delta_x[11] + nom_x[11];
   out_2733090674691635033[12] = delta_x[12] + nom_x[12];
   out_2733090674691635033[13] = delta_x[13] + nom_x[13];
   out_2733090674691635033[14] = delta_x[14] + nom_x[14];
   out_2733090674691635033[15] = delta_x[15] + nom_x[15];
   out_2733090674691635033[16] = delta_x[16] + nom_x[16];
   out_2733090674691635033[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_4824945243742134) {
   out_4824945243742134[0] = -nom_x[0] + true_x[0];
   out_4824945243742134[1] = -nom_x[1] + true_x[1];
   out_4824945243742134[2] = -nom_x[2] + true_x[2];
   out_4824945243742134[3] = -nom_x[3] + true_x[3];
   out_4824945243742134[4] = -nom_x[4] + true_x[4];
   out_4824945243742134[5] = -nom_x[5] + true_x[5];
   out_4824945243742134[6] = -nom_x[6] + true_x[6];
   out_4824945243742134[7] = -nom_x[7] + true_x[7];
   out_4824945243742134[8] = -nom_x[8] + true_x[8];
   out_4824945243742134[9] = -nom_x[9] + true_x[9];
   out_4824945243742134[10] = -nom_x[10] + true_x[10];
   out_4824945243742134[11] = -nom_x[11] + true_x[11];
   out_4824945243742134[12] = -nom_x[12] + true_x[12];
   out_4824945243742134[13] = -nom_x[13] + true_x[13];
   out_4824945243742134[14] = -nom_x[14] + true_x[14];
   out_4824945243742134[15] = -nom_x[15] + true_x[15];
   out_4824945243742134[16] = -nom_x[16] + true_x[16];
   out_4824945243742134[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_4568817892774934664) {
   out_4568817892774934664[0] = 1.0;
   out_4568817892774934664[1] = 0.0;
   out_4568817892774934664[2] = 0.0;
   out_4568817892774934664[3] = 0.0;
   out_4568817892774934664[4] = 0.0;
   out_4568817892774934664[5] = 0.0;
   out_4568817892774934664[6] = 0.0;
   out_4568817892774934664[7] = 0.0;
   out_4568817892774934664[8] = 0.0;
   out_4568817892774934664[9] = 0.0;
   out_4568817892774934664[10] = 0.0;
   out_4568817892774934664[11] = 0.0;
   out_4568817892774934664[12] = 0.0;
   out_4568817892774934664[13] = 0.0;
   out_4568817892774934664[14] = 0.0;
   out_4568817892774934664[15] = 0.0;
   out_4568817892774934664[16] = 0.0;
   out_4568817892774934664[17] = 0.0;
   out_4568817892774934664[18] = 0.0;
   out_4568817892774934664[19] = 1.0;
   out_4568817892774934664[20] = 0.0;
   out_4568817892774934664[21] = 0.0;
   out_4568817892774934664[22] = 0.0;
   out_4568817892774934664[23] = 0.0;
   out_4568817892774934664[24] = 0.0;
   out_4568817892774934664[25] = 0.0;
   out_4568817892774934664[26] = 0.0;
   out_4568817892774934664[27] = 0.0;
   out_4568817892774934664[28] = 0.0;
   out_4568817892774934664[29] = 0.0;
   out_4568817892774934664[30] = 0.0;
   out_4568817892774934664[31] = 0.0;
   out_4568817892774934664[32] = 0.0;
   out_4568817892774934664[33] = 0.0;
   out_4568817892774934664[34] = 0.0;
   out_4568817892774934664[35] = 0.0;
   out_4568817892774934664[36] = 0.0;
   out_4568817892774934664[37] = 0.0;
   out_4568817892774934664[38] = 1.0;
   out_4568817892774934664[39] = 0.0;
   out_4568817892774934664[40] = 0.0;
   out_4568817892774934664[41] = 0.0;
   out_4568817892774934664[42] = 0.0;
   out_4568817892774934664[43] = 0.0;
   out_4568817892774934664[44] = 0.0;
   out_4568817892774934664[45] = 0.0;
   out_4568817892774934664[46] = 0.0;
   out_4568817892774934664[47] = 0.0;
   out_4568817892774934664[48] = 0.0;
   out_4568817892774934664[49] = 0.0;
   out_4568817892774934664[50] = 0.0;
   out_4568817892774934664[51] = 0.0;
   out_4568817892774934664[52] = 0.0;
   out_4568817892774934664[53] = 0.0;
   out_4568817892774934664[54] = 0.0;
   out_4568817892774934664[55] = 0.0;
   out_4568817892774934664[56] = 0.0;
   out_4568817892774934664[57] = 1.0;
   out_4568817892774934664[58] = 0.0;
   out_4568817892774934664[59] = 0.0;
   out_4568817892774934664[60] = 0.0;
   out_4568817892774934664[61] = 0.0;
   out_4568817892774934664[62] = 0.0;
   out_4568817892774934664[63] = 0.0;
   out_4568817892774934664[64] = 0.0;
   out_4568817892774934664[65] = 0.0;
   out_4568817892774934664[66] = 0.0;
   out_4568817892774934664[67] = 0.0;
   out_4568817892774934664[68] = 0.0;
   out_4568817892774934664[69] = 0.0;
   out_4568817892774934664[70] = 0.0;
   out_4568817892774934664[71] = 0.0;
   out_4568817892774934664[72] = 0.0;
   out_4568817892774934664[73] = 0.0;
   out_4568817892774934664[74] = 0.0;
   out_4568817892774934664[75] = 0.0;
   out_4568817892774934664[76] = 1.0;
   out_4568817892774934664[77] = 0.0;
   out_4568817892774934664[78] = 0.0;
   out_4568817892774934664[79] = 0.0;
   out_4568817892774934664[80] = 0.0;
   out_4568817892774934664[81] = 0.0;
   out_4568817892774934664[82] = 0.0;
   out_4568817892774934664[83] = 0.0;
   out_4568817892774934664[84] = 0.0;
   out_4568817892774934664[85] = 0.0;
   out_4568817892774934664[86] = 0.0;
   out_4568817892774934664[87] = 0.0;
   out_4568817892774934664[88] = 0.0;
   out_4568817892774934664[89] = 0.0;
   out_4568817892774934664[90] = 0.0;
   out_4568817892774934664[91] = 0.0;
   out_4568817892774934664[92] = 0.0;
   out_4568817892774934664[93] = 0.0;
   out_4568817892774934664[94] = 0.0;
   out_4568817892774934664[95] = 1.0;
   out_4568817892774934664[96] = 0.0;
   out_4568817892774934664[97] = 0.0;
   out_4568817892774934664[98] = 0.0;
   out_4568817892774934664[99] = 0.0;
   out_4568817892774934664[100] = 0.0;
   out_4568817892774934664[101] = 0.0;
   out_4568817892774934664[102] = 0.0;
   out_4568817892774934664[103] = 0.0;
   out_4568817892774934664[104] = 0.0;
   out_4568817892774934664[105] = 0.0;
   out_4568817892774934664[106] = 0.0;
   out_4568817892774934664[107] = 0.0;
   out_4568817892774934664[108] = 0.0;
   out_4568817892774934664[109] = 0.0;
   out_4568817892774934664[110] = 0.0;
   out_4568817892774934664[111] = 0.0;
   out_4568817892774934664[112] = 0.0;
   out_4568817892774934664[113] = 0.0;
   out_4568817892774934664[114] = 1.0;
   out_4568817892774934664[115] = 0.0;
   out_4568817892774934664[116] = 0.0;
   out_4568817892774934664[117] = 0.0;
   out_4568817892774934664[118] = 0.0;
   out_4568817892774934664[119] = 0.0;
   out_4568817892774934664[120] = 0.0;
   out_4568817892774934664[121] = 0.0;
   out_4568817892774934664[122] = 0.0;
   out_4568817892774934664[123] = 0.0;
   out_4568817892774934664[124] = 0.0;
   out_4568817892774934664[125] = 0.0;
   out_4568817892774934664[126] = 0.0;
   out_4568817892774934664[127] = 0.0;
   out_4568817892774934664[128] = 0.0;
   out_4568817892774934664[129] = 0.0;
   out_4568817892774934664[130] = 0.0;
   out_4568817892774934664[131] = 0.0;
   out_4568817892774934664[132] = 0.0;
   out_4568817892774934664[133] = 1.0;
   out_4568817892774934664[134] = 0.0;
   out_4568817892774934664[135] = 0.0;
   out_4568817892774934664[136] = 0.0;
   out_4568817892774934664[137] = 0.0;
   out_4568817892774934664[138] = 0.0;
   out_4568817892774934664[139] = 0.0;
   out_4568817892774934664[140] = 0.0;
   out_4568817892774934664[141] = 0.0;
   out_4568817892774934664[142] = 0.0;
   out_4568817892774934664[143] = 0.0;
   out_4568817892774934664[144] = 0.0;
   out_4568817892774934664[145] = 0.0;
   out_4568817892774934664[146] = 0.0;
   out_4568817892774934664[147] = 0.0;
   out_4568817892774934664[148] = 0.0;
   out_4568817892774934664[149] = 0.0;
   out_4568817892774934664[150] = 0.0;
   out_4568817892774934664[151] = 0.0;
   out_4568817892774934664[152] = 1.0;
   out_4568817892774934664[153] = 0.0;
   out_4568817892774934664[154] = 0.0;
   out_4568817892774934664[155] = 0.0;
   out_4568817892774934664[156] = 0.0;
   out_4568817892774934664[157] = 0.0;
   out_4568817892774934664[158] = 0.0;
   out_4568817892774934664[159] = 0.0;
   out_4568817892774934664[160] = 0.0;
   out_4568817892774934664[161] = 0.0;
   out_4568817892774934664[162] = 0.0;
   out_4568817892774934664[163] = 0.0;
   out_4568817892774934664[164] = 0.0;
   out_4568817892774934664[165] = 0.0;
   out_4568817892774934664[166] = 0.0;
   out_4568817892774934664[167] = 0.0;
   out_4568817892774934664[168] = 0.0;
   out_4568817892774934664[169] = 0.0;
   out_4568817892774934664[170] = 0.0;
   out_4568817892774934664[171] = 1.0;
   out_4568817892774934664[172] = 0.0;
   out_4568817892774934664[173] = 0.0;
   out_4568817892774934664[174] = 0.0;
   out_4568817892774934664[175] = 0.0;
   out_4568817892774934664[176] = 0.0;
   out_4568817892774934664[177] = 0.0;
   out_4568817892774934664[178] = 0.0;
   out_4568817892774934664[179] = 0.0;
   out_4568817892774934664[180] = 0.0;
   out_4568817892774934664[181] = 0.0;
   out_4568817892774934664[182] = 0.0;
   out_4568817892774934664[183] = 0.0;
   out_4568817892774934664[184] = 0.0;
   out_4568817892774934664[185] = 0.0;
   out_4568817892774934664[186] = 0.0;
   out_4568817892774934664[187] = 0.0;
   out_4568817892774934664[188] = 0.0;
   out_4568817892774934664[189] = 0.0;
   out_4568817892774934664[190] = 1.0;
   out_4568817892774934664[191] = 0.0;
   out_4568817892774934664[192] = 0.0;
   out_4568817892774934664[193] = 0.0;
   out_4568817892774934664[194] = 0.0;
   out_4568817892774934664[195] = 0.0;
   out_4568817892774934664[196] = 0.0;
   out_4568817892774934664[197] = 0.0;
   out_4568817892774934664[198] = 0.0;
   out_4568817892774934664[199] = 0.0;
   out_4568817892774934664[200] = 0.0;
   out_4568817892774934664[201] = 0.0;
   out_4568817892774934664[202] = 0.0;
   out_4568817892774934664[203] = 0.0;
   out_4568817892774934664[204] = 0.0;
   out_4568817892774934664[205] = 0.0;
   out_4568817892774934664[206] = 0.0;
   out_4568817892774934664[207] = 0.0;
   out_4568817892774934664[208] = 0.0;
   out_4568817892774934664[209] = 1.0;
   out_4568817892774934664[210] = 0.0;
   out_4568817892774934664[211] = 0.0;
   out_4568817892774934664[212] = 0.0;
   out_4568817892774934664[213] = 0.0;
   out_4568817892774934664[214] = 0.0;
   out_4568817892774934664[215] = 0.0;
   out_4568817892774934664[216] = 0.0;
   out_4568817892774934664[217] = 0.0;
   out_4568817892774934664[218] = 0.0;
   out_4568817892774934664[219] = 0.0;
   out_4568817892774934664[220] = 0.0;
   out_4568817892774934664[221] = 0.0;
   out_4568817892774934664[222] = 0.0;
   out_4568817892774934664[223] = 0.0;
   out_4568817892774934664[224] = 0.0;
   out_4568817892774934664[225] = 0.0;
   out_4568817892774934664[226] = 0.0;
   out_4568817892774934664[227] = 0.0;
   out_4568817892774934664[228] = 1.0;
   out_4568817892774934664[229] = 0.0;
   out_4568817892774934664[230] = 0.0;
   out_4568817892774934664[231] = 0.0;
   out_4568817892774934664[232] = 0.0;
   out_4568817892774934664[233] = 0.0;
   out_4568817892774934664[234] = 0.0;
   out_4568817892774934664[235] = 0.0;
   out_4568817892774934664[236] = 0.0;
   out_4568817892774934664[237] = 0.0;
   out_4568817892774934664[238] = 0.0;
   out_4568817892774934664[239] = 0.0;
   out_4568817892774934664[240] = 0.0;
   out_4568817892774934664[241] = 0.0;
   out_4568817892774934664[242] = 0.0;
   out_4568817892774934664[243] = 0.0;
   out_4568817892774934664[244] = 0.0;
   out_4568817892774934664[245] = 0.0;
   out_4568817892774934664[246] = 0.0;
   out_4568817892774934664[247] = 1.0;
   out_4568817892774934664[248] = 0.0;
   out_4568817892774934664[249] = 0.0;
   out_4568817892774934664[250] = 0.0;
   out_4568817892774934664[251] = 0.0;
   out_4568817892774934664[252] = 0.0;
   out_4568817892774934664[253] = 0.0;
   out_4568817892774934664[254] = 0.0;
   out_4568817892774934664[255] = 0.0;
   out_4568817892774934664[256] = 0.0;
   out_4568817892774934664[257] = 0.0;
   out_4568817892774934664[258] = 0.0;
   out_4568817892774934664[259] = 0.0;
   out_4568817892774934664[260] = 0.0;
   out_4568817892774934664[261] = 0.0;
   out_4568817892774934664[262] = 0.0;
   out_4568817892774934664[263] = 0.0;
   out_4568817892774934664[264] = 0.0;
   out_4568817892774934664[265] = 0.0;
   out_4568817892774934664[266] = 1.0;
   out_4568817892774934664[267] = 0.0;
   out_4568817892774934664[268] = 0.0;
   out_4568817892774934664[269] = 0.0;
   out_4568817892774934664[270] = 0.0;
   out_4568817892774934664[271] = 0.0;
   out_4568817892774934664[272] = 0.0;
   out_4568817892774934664[273] = 0.0;
   out_4568817892774934664[274] = 0.0;
   out_4568817892774934664[275] = 0.0;
   out_4568817892774934664[276] = 0.0;
   out_4568817892774934664[277] = 0.0;
   out_4568817892774934664[278] = 0.0;
   out_4568817892774934664[279] = 0.0;
   out_4568817892774934664[280] = 0.0;
   out_4568817892774934664[281] = 0.0;
   out_4568817892774934664[282] = 0.0;
   out_4568817892774934664[283] = 0.0;
   out_4568817892774934664[284] = 0.0;
   out_4568817892774934664[285] = 1.0;
   out_4568817892774934664[286] = 0.0;
   out_4568817892774934664[287] = 0.0;
   out_4568817892774934664[288] = 0.0;
   out_4568817892774934664[289] = 0.0;
   out_4568817892774934664[290] = 0.0;
   out_4568817892774934664[291] = 0.0;
   out_4568817892774934664[292] = 0.0;
   out_4568817892774934664[293] = 0.0;
   out_4568817892774934664[294] = 0.0;
   out_4568817892774934664[295] = 0.0;
   out_4568817892774934664[296] = 0.0;
   out_4568817892774934664[297] = 0.0;
   out_4568817892774934664[298] = 0.0;
   out_4568817892774934664[299] = 0.0;
   out_4568817892774934664[300] = 0.0;
   out_4568817892774934664[301] = 0.0;
   out_4568817892774934664[302] = 0.0;
   out_4568817892774934664[303] = 0.0;
   out_4568817892774934664[304] = 1.0;
   out_4568817892774934664[305] = 0.0;
   out_4568817892774934664[306] = 0.0;
   out_4568817892774934664[307] = 0.0;
   out_4568817892774934664[308] = 0.0;
   out_4568817892774934664[309] = 0.0;
   out_4568817892774934664[310] = 0.0;
   out_4568817892774934664[311] = 0.0;
   out_4568817892774934664[312] = 0.0;
   out_4568817892774934664[313] = 0.0;
   out_4568817892774934664[314] = 0.0;
   out_4568817892774934664[315] = 0.0;
   out_4568817892774934664[316] = 0.0;
   out_4568817892774934664[317] = 0.0;
   out_4568817892774934664[318] = 0.0;
   out_4568817892774934664[319] = 0.0;
   out_4568817892774934664[320] = 0.0;
   out_4568817892774934664[321] = 0.0;
   out_4568817892774934664[322] = 0.0;
   out_4568817892774934664[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_86357426592023282) {
   out_86357426592023282[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_86357426592023282[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_86357426592023282[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_86357426592023282[3] = dt*state[12] + state[3];
   out_86357426592023282[4] = dt*state[13] + state[4];
   out_86357426592023282[5] = dt*state[14] + state[5];
   out_86357426592023282[6] = state[6];
   out_86357426592023282[7] = state[7];
   out_86357426592023282[8] = state[8];
   out_86357426592023282[9] = state[9];
   out_86357426592023282[10] = state[10];
   out_86357426592023282[11] = state[11];
   out_86357426592023282[12] = state[12];
   out_86357426592023282[13] = state[13];
   out_86357426592023282[14] = state[14];
   out_86357426592023282[15] = state[15];
   out_86357426592023282[16] = state[16];
   out_86357426592023282[17] = state[17];
}
void F_fun(double *state, double dt, double *out_2773089758876236815) {
   out_2773089758876236815[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2773089758876236815[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2773089758876236815[2] = 0;
   out_2773089758876236815[3] = 0;
   out_2773089758876236815[4] = 0;
   out_2773089758876236815[5] = 0;
   out_2773089758876236815[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2773089758876236815[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2773089758876236815[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_2773089758876236815[9] = 0;
   out_2773089758876236815[10] = 0;
   out_2773089758876236815[11] = 0;
   out_2773089758876236815[12] = 0;
   out_2773089758876236815[13] = 0;
   out_2773089758876236815[14] = 0;
   out_2773089758876236815[15] = 0;
   out_2773089758876236815[16] = 0;
   out_2773089758876236815[17] = 0;
   out_2773089758876236815[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2773089758876236815[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2773089758876236815[20] = 0;
   out_2773089758876236815[21] = 0;
   out_2773089758876236815[22] = 0;
   out_2773089758876236815[23] = 0;
   out_2773089758876236815[24] = 0;
   out_2773089758876236815[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2773089758876236815[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_2773089758876236815[27] = 0;
   out_2773089758876236815[28] = 0;
   out_2773089758876236815[29] = 0;
   out_2773089758876236815[30] = 0;
   out_2773089758876236815[31] = 0;
   out_2773089758876236815[32] = 0;
   out_2773089758876236815[33] = 0;
   out_2773089758876236815[34] = 0;
   out_2773089758876236815[35] = 0;
   out_2773089758876236815[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2773089758876236815[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2773089758876236815[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2773089758876236815[39] = 0;
   out_2773089758876236815[40] = 0;
   out_2773089758876236815[41] = 0;
   out_2773089758876236815[42] = 0;
   out_2773089758876236815[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2773089758876236815[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_2773089758876236815[45] = 0;
   out_2773089758876236815[46] = 0;
   out_2773089758876236815[47] = 0;
   out_2773089758876236815[48] = 0;
   out_2773089758876236815[49] = 0;
   out_2773089758876236815[50] = 0;
   out_2773089758876236815[51] = 0;
   out_2773089758876236815[52] = 0;
   out_2773089758876236815[53] = 0;
   out_2773089758876236815[54] = 0;
   out_2773089758876236815[55] = 0;
   out_2773089758876236815[56] = 0;
   out_2773089758876236815[57] = 1;
   out_2773089758876236815[58] = 0;
   out_2773089758876236815[59] = 0;
   out_2773089758876236815[60] = 0;
   out_2773089758876236815[61] = 0;
   out_2773089758876236815[62] = 0;
   out_2773089758876236815[63] = 0;
   out_2773089758876236815[64] = 0;
   out_2773089758876236815[65] = 0;
   out_2773089758876236815[66] = dt;
   out_2773089758876236815[67] = 0;
   out_2773089758876236815[68] = 0;
   out_2773089758876236815[69] = 0;
   out_2773089758876236815[70] = 0;
   out_2773089758876236815[71] = 0;
   out_2773089758876236815[72] = 0;
   out_2773089758876236815[73] = 0;
   out_2773089758876236815[74] = 0;
   out_2773089758876236815[75] = 0;
   out_2773089758876236815[76] = 1;
   out_2773089758876236815[77] = 0;
   out_2773089758876236815[78] = 0;
   out_2773089758876236815[79] = 0;
   out_2773089758876236815[80] = 0;
   out_2773089758876236815[81] = 0;
   out_2773089758876236815[82] = 0;
   out_2773089758876236815[83] = 0;
   out_2773089758876236815[84] = 0;
   out_2773089758876236815[85] = dt;
   out_2773089758876236815[86] = 0;
   out_2773089758876236815[87] = 0;
   out_2773089758876236815[88] = 0;
   out_2773089758876236815[89] = 0;
   out_2773089758876236815[90] = 0;
   out_2773089758876236815[91] = 0;
   out_2773089758876236815[92] = 0;
   out_2773089758876236815[93] = 0;
   out_2773089758876236815[94] = 0;
   out_2773089758876236815[95] = 1;
   out_2773089758876236815[96] = 0;
   out_2773089758876236815[97] = 0;
   out_2773089758876236815[98] = 0;
   out_2773089758876236815[99] = 0;
   out_2773089758876236815[100] = 0;
   out_2773089758876236815[101] = 0;
   out_2773089758876236815[102] = 0;
   out_2773089758876236815[103] = 0;
   out_2773089758876236815[104] = dt;
   out_2773089758876236815[105] = 0;
   out_2773089758876236815[106] = 0;
   out_2773089758876236815[107] = 0;
   out_2773089758876236815[108] = 0;
   out_2773089758876236815[109] = 0;
   out_2773089758876236815[110] = 0;
   out_2773089758876236815[111] = 0;
   out_2773089758876236815[112] = 0;
   out_2773089758876236815[113] = 0;
   out_2773089758876236815[114] = 1;
   out_2773089758876236815[115] = 0;
   out_2773089758876236815[116] = 0;
   out_2773089758876236815[117] = 0;
   out_2773089758876236815[118] = 0;
   out_2773089758876236815[119] = 0;
   out_2773089758876236815[120] = 0;
   out_2773089758876236815[121] = 0;
   out_2773089758876236815[122] = 0;
   out_2773089758876236815[123] = 0;
   out_2773089758876236815[124] = 0;
   out_2773089758876236815[125] = 0;
   out_2773089758876236815[126] = 0;
   out_2773089758876236815[127] = 0;
   out_2773089758876236815[128] = 0;
   out_2773089758876236815[129] = 0;
   out_2773089758876236815[130] = 0;
   out_2773089758876236815[131] = 0;
   out_2773089758876236815[132] = 0;
   out_2773089758876236815[133] = 1;
   out_2773089758876236815[134] = 0;
   out_2773089758876236815[135] = 0;
   out_2773089758876236815[136] = 0;
   out_2773089758876236815[137] = 0;
   out_2773089758876236815[138] = 0;
   out_2773089758876236815[139] = 0;
   out_2773089758876236815[140] = 0;
   out_2773089758876236815[141] = 0;
   out_2773089758876236815[142] = 0;
   out_2773089758876236815[143] = 0;
   out_2773089758876236815[144] = 0;
   out_2773089758876236815[145] = 0;
   out_2773089758876236815[146] = 0;
   out_2773089758876236815[147] = 0;
   out_2773089758876236815[148] = 0;
   out_2773089758876236815[149] = 0;
   out_2773089758876236815[150] = 0;
   out_2773089758876236815[151] = 0;
   out_2773089758876236815[152] = 1;
   out_2773089758876236815[153] = 0;
   out_2773089758876236815[154] = 0;
   out_2773089758876236815[155] = 0;
   out_2773089758876236815[156] = 0;
   out_2773089758876236815[157] = 0;
   out_2773089758876236815[158] = 0;
   out_2773089758876236815[159] = 0;
   out_2773089758876236815[160] = 0;
   out_2773089758876236815[161] = 0;
   out_2773089758876236815[162] = 0;
   out_2773089758876236815[163] = 0;
   out_2773089758876236815[164] = 0;
   out_2773089758876236815[165] = 0;
   out_2773089758876236815[166] = 0;
   out_2773089758876236815[167] = 0;
   out_2773089758876236815[168] = 0;
   out_2773089758876236815[169] = 0;
   out_2773089758876236815[170] = 0;
   out_2773089758876236815[171] = 1;
   out_2773089758876236815[172] = 0;
   out_2773089758876236815[173] = 0;
   out_2773089758876236815[174] = 0;
   out_2773089758876236815[175] = 0;
   out_2773089758876236815[176] = 0;
   out_2773089758876236815[177] = 0;
   out_2773089758876236815[178] = 0;
   out_2773089758876236815[179] = 0;
   out_2773089758876236815[180] = 0;
   out_2773089758876236815[181] = 0;
   out_2773089758876236815[182] = 0;
   out_2773089758876236815[183] = 0;
   out_2773089758876236815[184] = 0;
   out_2773089758876236815[185] = 0;
   out_2773089758876236815[186] = 0;
   out_2773089758876236815[187] = 0;
   out_2773089758876236815[188] = 0;
   out_2773089758876236815[189] = 0;
   out_2773089758876236815[190] = 1;
   out_2773089758876236815[191] = 0;
   out_2773089758876236815[192] = 0;
   out_2773089758876236815[193] = 0;
   out_2773089758876236815[194] = 0;
   out_2773089758876236815[195] = 0;
   out_2773089758876236815[196] = 0;
   out_2773089758876236815[197] = 0;
   out_2773089758876236815[198] = 0;
   out_2773089758876236815[199] = 0;
   out_2773089758876236815[200] = 0;
   out_2773089758876236815[201] = 0;
   out_2773089758876236815[202] = 0;
   out_2773089758876236815[203] = 0;
   out_2773089758876236815[204] = 0;
   out_2773089758876236815[205] = 0;
   out_2773089758876236815[206] = 0;
   out_2773089758876236815[207] = 0;
   out_2773089758876236815[208] = 0;
   out_2773089758876236815[209] = 1;
   out_2773089758876236815[210] = 0;
   out_2773089758876236815[211] = 0;
   out_2773089758876236815[212] = 0;
   out_2773089758876236815[213] = 0;
   out_2773089758876236815[214] = 0;
   out_2773089758876236815[215] = 0;
   out_2773089758876236815[216] = 0;
   out_2773089758876236815[217] = 0;
   out_2773089758876236815[218] = 0;
   out_2773089758876236815[219] = 0;
   out_2773089758876236815[220] = 0;
   out_2773089758876236815[221] = 0;
   out_2773089758876236815[222] = 0;
   out_2773089758876236815[223] = 0;
   out_2773089758876236815[224] = 0;
   out_2773089758876236815[225] = 0;
   out_2773089758876236815[226] = 0;
   out_2773089758876236815[227] = 0;
   out_2773089758876236815[228] = 1;
   out_2773089758876236815[229] = 0;
   out_2773089758876236815[230] = 0;
   out_2773089758876236815[231] = 0;
   out_2773089758876236815[232] = 0;
   out_2773089758876236815[233] = 0;
   out_2773089758876236815[234] = 0;
   out_2773089758876236815[235] = 0;
   out_2773089758876236815[236] = 0;
   out_2773089758876236815[237] = 0;
   out_2773089758876236815[238] = 0;
   out_2773089758876236815[239] = 0;
   out_2773089758876236815[240] = 0;
   out_2773089758876236815[241] = 0;
   out_2773089758876236815[242] = 0;
   out_2773089758876236815[243] = 0;
   out_2773089758876236815[244] = 0;
   out_2773089758876236815[245] = 0;
   out_2773089758876236815[246] = 0;
   out_2773089758876236815[247] = 1;
   out_2773089758876236815[248] = 0;
   out_2773089758876236815[249] = 0;
   out_2773089758876236815[250] = 0;
   out_2773089758876236815[251] = 0;
   out_2773089758876236815[252] = 0;
   out_2773089758876236815[253] = 0;
   out_2773089758876236815[254] = 0;
   out_2773089758876236815[255] = 0;
   out_2773089758876236815[256] = 0;
   out_2773089758876236815[257] = 0;
   out_2773089758876236815[258] = 0;
   out_2773089758876236815[259] = 0;
   out_2773089758876236815[260] = 0;
   out_2773089758876236815[261] = 0;
   out_2773089758876236815[262] = 0;
   out_2773089758876236815[263] = 0;
   out_2773089758876236815[264] = 0;
   out_2773089758876236815[265] = 0;
   out_2773089758876236815[266] = 1;
   out_2773089758876236815[267] = 0;
   out_2773089758876236815[268] = 0;
   out_2773089758876236815[269] = 0;
   out_2773089758876236815[270] = 0;
   out_2773089758876236815[271] = 0;
   out_2773089758876236815[272] = 0;
   out_2773089758876236815[273] = 0;
   out_2773089758876236815[274] = 0;
   out_2773089758876236815[275] = 0;
   out_2773089758876236815[276] = 0;
   out_2773089758876236815[277] = 0;
   out_2773089758876236815[278] = 0;
   out_2773089758876236815[279] = 0;
   out_2773089758876236815[280] = 0;
   out_2773089758876236815[281] = 0;
   out_2773089758876236815[282] = 0;
   out_2773089758876236815[283] = 0;
   out_2773089758876236815[284] = 0;
   out_2773089758876236815[285] = 1;
   out_2773089758876236815[286] = 0;
   out_2773089758876236815[287] = 0;
   out_2773089758876236815[288] = 0;
   out_2773089758876236815[289] = 0;
   out_2773089758876236815[290] = 0;
   out_2773089758876236815[291] = 0;
   out_2773089758876236815[292] = 0;
   out_2773089758876236815[293] = 0;
   out_2773089758876236815[294] = 0;
   out_2773089758876236815[295] = 0;
   out_2773089758876236815[296] = 0;
   out_2773089758876236815[297] = 0;
   out_2773089758876236815[298] = 0;
   out_2773089758876236815[299] = 0;
   out_2773089758876236815[300] = 0;
   out_2773089758876236815[301] = 0;
   out_2773089758876236815[302] = 0;
   out_2773089758876236815[303] = 0;
   out_2773089758876236815[304] = 1;
   out_2773089758876236815[305] = 0;
   out_2773089758876236815[306] = 0;
   out_2773089758876236815[307] = 0;
   out_2773089758876236815[308] = 0;
   out_2773089758876236815[309] = 0;
   out_2773089758876236815[310] = 0;
   out_2773089758876236815[311] = 0;
   out_2773089758876236815[312] = 0;
   out_2773089758876236815[313] = 0;
   out_2773089758876236815[314] = 0;
   out_2773089758876236815[315] = 0;
   out_2773089758876236815[316] = 0;
   out_2773089758876236815[317] = 0;
   out_2773089758876236815[318] = 0;
   out_2773089758876236815[319] = 0;
   out_2773089758876236815[320] = 0;
   out_2773089758876236815[321] = 0;
   out_2773089758876236815[322] = 0;
   out_2773089758876236815[323] = 1;
}
void h_4(double *state, double *unused, double *out_5072321414203317624) {
   out_5072321414203317624[0] = state[6] + state[9];
   out_5072321414203317624[1] = state[7] + state[10];
   out_5072321414203317624[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_7576438927050101100) {
   out_7576438927050101100[0] = 0;
   out_7576438927050101100[1] = 0;
   out_7576438927050101100[2] = 0;
   out_7576438927050101100[3] = 0;
   out_7576438927050101100[4] = 0;
   out_7576438927050101100[5] = 0;
   out_7576438927050101100[6] = 1;
   out_7576438927050101100[7] = 0;
   out_7576438927050101100[8] = 0;
   out_7576438927050101100[9] = 1;
   out_7576438927050101100[10] = 0;
   out_7576438927050101100[11] = 0;
   out_7576438927050101100[12] = 0;
   out_7576438927050101100[13] = 0;
   out_7576438927050101100[14] = 0;
   out_7576438927050101100[15] = 0;
   out_7576438927050101100[16] = 0;
   out_7576438927050101100[17] = 0;
   out_7576438927050101100[18] = 0;
   out_7576438927050101100[19] = 0;
   out_7576438927050101100[20] = 0;
   out_7576438927050101100[21] = 0;
   out_7576438927050101100[22] = 0;
   out_7576438927050101100[23] = 0;
   out_7576438927050101100[24] = 0;
   out_7576438927050101100[25] = 1;
   out_7576438927050101100[26] = 0;
   out_7576438927050101100[27] = 0;
   out_7576438927050101100[28] = 1;
   out_7576438927050101100[29] = 0;
   out_7576438927050101100[30] = 0;
   out_7576438927050101100[31] = 0;
   out_7576438927050101100[32] = 0;
   out_7576438927050101100[33] = 0;
   out_7576438927050101100[34] = 0;
   out_7576438927050101100[35] = 0;
   out_7576438927050101100[36] = 0;
   out_7576438927050101100[37] = 0;
   out_7576438927050101100[38] = 0;
   out_7576438927050101100[39] = 0;
   out_7576438927050101100[40] = 0;
   out_7576438927050101100[41] = 0;
   out_7576438927050101100[42] = 0;
   out_7576438927050101100[43] = 0;
   out_7576438927050101100[44] = 1;
   out_7576438927050101100[45] = 0;
   out_7576438927050101100[46] = 0;
   out_7576438927050101100[47] = 1;
   out_7576438927050101100[48] = 0;
   out_7576438927050101100[49] = 0;
   out_7576438927050101100[50] = 0;
   out_7576438927050101100[51] = 0;
   out_7576438927050101100[52] = 0;
   out_7576438927050101100[53] = 0;
}
void h_10(double *state, double *unused, double *out_8806213563993108117) {
   out_8806213563993108117[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_8806213563993108117[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_8806213563993108117[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_5420184309961241813) {
   out_5420184309961241813[0] = 0;
   out_5420184309961241813[1] = 9.8100000000000005*cos(state[1]);
   out_5420184309961241813[2] = 0;
   out_5420184309961241813[3] = 0;
   out_5420184309961241813[4] = -state[8];
   out_5420184309961241813[5] = state[7];
   out_5420184309961241813[6] = 0;
   out_5420184309961241813[7] = state[5];
   out_5420184309961241813[8] = -state[4];
   out_5420184309961241813[9] = 0;
   out_5420184309961241813[10] = 0;
   out_5420184309961241813[11] = 0;
   out_5420184309961241813[12] = 1;
   out_5420184309961241813[13] = 0;
   out_5420184309961241813[14] = 0;
   out_5420184309961241813[15] = 1;
   out_5420184309961241813[16] = 0;
   out_5420184309961241813[17] = 0;
   out_5420184309961241813[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_5420184309961241813[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_5420184309961241813[20] = 0;
   out_5420184309961241813[21] = state[8];
   out_5420184309961241813[22] = 0;
   out_5420184309961241813[23] = -state[6];
   out_5420184309961241813[24] = -state[5];
   out_5420184309961241813[25] = 0;
   out_5420184309961241813[26] = state[3];
   out_5420184309961241813[27] = 0;
   out_5420184309961241813[28] = 0;
   out_5420184309961241813[29] = 0;
   out_5420184309961241813[30] = 0;
   out_5420184309961241813[31] = 1;
   out_5420184309961241813[32] = 0;
   out_5420184309961241813[33] = 0;
   out_5420184309961241813[34] = 1;
   out_5420184309961241813[35] = 0;
   out_5420184309961241813[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_5420184309961241813[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_5420184309961241813[38] = 0;
   out_5420184309961241813[39] = -state[7];
   out_5420184309961241813[40] = state[6];
   out_5420184309961241813[41] = 0;
   out_5420184309961241813[42] = state[4];
   out_5420184309961241813[43] = -state[3];
   out_5420184309961241813[44] = 0;
   out_5420184309961241813[45] = 0;
   out_5420184309961241813[46] = 0;
   out_5420184309961241813[47] = 0;
   out_5420184309961241813[48] = 0;
   out_5420184309961241813[49] = 0;
   out_5420184309961241813[50] = 1;
   out_5420184309961241813[51] = 0;
   out_5420184309961241813[52] = 0;
   out_5420184309961241813[53] = 1;
}
void h_13(double *state, double *unused, double *out_7542667669284609753) {
   out_7542667669284609753[0] = state[3];
   out_7542667669284609753[1] = state[4];
   out_7542667669284609753[2] = state[5];
}
void H_13(double *state, double *unused, double *out_3259673938342749587) {
   out_3259673938342749587[0] = 0;
   out_3259673938342749587[1] = 0;
   out_3259673938342749587[2] = 0;
   out_3259673938342749587[3] = 1;
   out_3259673938342749587[4] = 0;
   out_3259673938342749587[5] = 0;
   out_3259673938342749587[6] = 0;
   out_3259673938342749587[7] = 0;
   out_3259673938342749587[8] = 0;
   out_3259673938342749587[9] = 0;
   out_3259673938342749587[10] = 0;
   out_3259673938342749587[11] = 0;
   out_3259673938342749587[12] = 0;
   out_3259673938342749587[13] = 0;
   out_3259673938342749587[14] = 0;
   out_3259673938342749587[15] = 0;
   out_3259673938342749587[16] = 0;
   out_3259673938342749587[17] = 0;
   out_3259673938342749587[18] = 0;
   out_3259673938342749587[19] = 0;
   out_3259673938342749587[20] = 0;
   out_3259673938342749587[21] = 0;
   out_3259673938342749587[22] = 1;
   out_3259673938342749587[23] = 0;
   out_3259673938342749587[24] = 0;
   out_3259673938342749587[25] = 0;
   out_3259673938342749587[26] = 0;
   out_3259673938342749587[27] = 0;
   out_3259673938342749587[28] = 0;
   out_3259673938342749587[29] = 0;
   out_3259673938342749587[30] = 0;
   out_3259673938342749587[31] = 0;
   out_3259673938342749587[32] = 0;
   out_3259673938342749587[33] = 0;
   out_3259673938342749587[34] = 0;
   out_3259673938342749587[35] = 0;
   out_3259673938342749587[36] = 0;
   out_3259673938342749587[37] = 0;
   out_3259673938342749587[38] = 0;
   out_3259673938342749587[39] = 0;
   out_3259673938342749587[40] = 0;
   out_3259673938342749587[41] = 1;
   out_3259673938342749587[42] = 0;
   out_3259673938342749587[43] = 0;
   out_3259673938342749587[44] = 0;
   out_3259673938342749587[45] = 0;
   out_3259673938342749587[46] = 0;
   out_3259673938342749587[47] = 0;
   out_3259673938342749587[48] = 0;
   out_3259673938342749587[49] = 0;
   out_3259673938342749587[50] = 0;
   out_3259673938342749587[51] = 0;
   out_3259673938342749587[52] = 0;
   out_3259673938342749587[53] = 0;
}
void h_14(double *state, double *unused, double *out_6018915235607293434) {
   out_6018915235607293434[0] = state[6];
   out_6018915235607293434[1] = state[7];
   out_6018915235607293434[2] = state[8];
}
void H_14(double *state, double *unused, double *out_4493650494754728804) {
   out_4493650494754728804[0] = 0;
   out_4493650494754728804[1] = 0;
   out_4493650494754728804[2] = 0;
   out_4493650494754728804[3] = 0;
   out_4493650494754728804[4] = 0;
   out_4493650494754728804[5] = 0;
   out_4493650494754728804[6] = 1;
   out_4493650494754728804[7] = 0;
   out_4493650494754728804[8] = 0;
   out_4493650494754728804[9] = 0;
   out_4493650494754728804[10] = 0;
   out_4493650494754728804[11] = 0;
   out_4493650494754728804[12] = 0;
   out_4493650494754728804[13] = 0;
   out_4493650494754728804[14] = 0;
   out_4493650494754728804[15] = 0;
   out_4493650494754728804[16] = 0;
   out_4493650494754728804[17] = 0;
   out_4493650494754728804[18] = 0;
   out_4493650494754728804[19] = 0;
   out_4493650494754728804[20] = 0;
   out_4493650494754728804[21] = 0;
   out_4493650494754728804[22] = 0;
   out_4493650494754728804[23] = 0;
   out_4493650494754728804[24] = 0;
   out_4493650494754728804[25] = 1;
   out_4493650494754728804[26] = 0;
   out_4493650494754728804[27] = 0;
   out_4493650494754728804[28] = 0;
   out_4493650494754728804[29] = 0;
   out_4493650494754728804[30] = 0;
   out_4493650494754728804[31] = 0;
   out_4493650494754728804[32] = 0;
   out_4493650494754728804[33] = 0;
   out_4493650494754728804[34] = 0;
   out_4493650494754728804[35] = 0;
   out_4493650494754728804[36] = 0;
   out_4493650494754728804[37] = 0;
   out_4493650494754728804[38] = 0;
   out_4493650494754728804[39] = 0;
   out_4493650494754728804[40] = 0;
   out_4493650494754728804[41] = 0;
   out_4493650494754728804[42] = 0;
   out_4493650494754728804[43] = 0;
   out_4493650494754728804[44] = 1;
   out_4493650494754728804[45] = 0;
   out_4493650494754728804[46] = 0;
   out_4493650494754728804[47] = 0;
   out_4493650494754728804[48] = 0;
   out_4493650494754728804[49] = 0;
   out_4493650494754728804[50] = 0;
   out_4493650494754728804[51] = 0;
   out_4493650494754728804[52] = 0;
   out_4493650494754728804[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_2733090674691635033) {
  err_fun(nom_x, delta_x, out_2733090674691635033);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_4824945243742134) {
  inv_err_fun(nom_x, true_x, out_4824945243742134);
}
void pose_H_mod_fun(double *state, double *out_4568817892774934664) {
  H_mod_fun(state, out_4568817892774934664);
}
void pose_f_fun(double *state, double dt, double *out_86357426592023282) {
  f_fun(state,  dt, out_86357426592023282);
}
void pose_F_fun(double *state, double dt, double *out_2773089758876236815) {
  F_fun(state,  dt, out_2773089758876236815);
}
void pose_h_4(double *state, double *unused, double *out_5072321414203317624) {
  h_4(state, unused, out_5072321414203317624);
}
void pose_H_4(double *state, double *unused, double *out_7576438927050101100) {
  H_4(state, unused, out_7576438927050101100);
}
void pose_h_10(double *state, double *unused, double *out_8806213563993108117) {
  h_10(state, unused, out_8806213563993108117);
}
void pose_H_10(double *state, double *unused, double *out_5420184309961241813) {
  H_10(state, unused, out_5420184309961241813);
}
void pose_h_13(double *state, double *unused, double *out_7542667669284609753) {
  h_13(state, unused, out_7542667669284609753);
}
void pose_H_13(double *state, double *unused, double *out_3259673938342749587) {
  H_13(state, unused, out_3259673938342749587);
}
void pose_h_14(double *state, double *unused, double *out_6018915235607293434) {
  h_14(state, unused, out_6018915235607293434);
}
void pose_H_14(double *state, double *unused, double *out_4493650494754728804) {
  H_14(state, unused, out_4493650494754728804);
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
