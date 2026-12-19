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
void err_fun(double *nom_x, double *delta_x, double *out_2525054476995030214) {
   out_2525054476995030214[0] = delta_x[0] + nom_x[0];
   out_2525054476995030214[1] = delta_x[1] + nom_x[1];
   out_2525054476995030214[2] = delta_x[2] + nom_x[2];
   out_2525054476995030214[3] = delta_x[3] + nom_x[3];
   out_2525054476995030214[4] = delta_x[4] + nom_x[4];
   out_2525054476995030214[5] = delta_x[5] + nom_x[5];
   out_2525054476995030214[6] = delta_x[6] + nom_x[6];
   out_2525054476995030214[7] = delta_x[7] + nom_x[7];
   out_2525054476995030214[8] = delta_x[8] + nom_x[8];
   out_2525054476995030214[9] = delta_x[9] + nom_x[9];
   out_2525054476995030214[10] = delta_x[10] + nom_x[10];
   out_2525054476995030214[11] = delta_x[11] + nom_x[11];
   out_2525054476995030214[12] = delta_x[12] + nom_x[12];
   out_2525054476995030214[13] = delta_x[13] + nom_x[13];
   out_2525054476995030214[14] = delta_x[14] + nom_x[14];
   out_2525054476995030214[15] = delta_x[15] + nom_x[15];
   out_2525054476995030214[16] = delta_x[16] + nom_x[16];
   out_2525054476995030214[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_3524379171995049040) {
   out_3524379171995049040[0] = -nom_x[0] + true_x[0];
   out_3524379171995049040[1] = -nom_x[1] + true_x[1];
   out_3524379171995049040[2] = -nom_x[2] + true_x[2];
   out_3524379171995049040[3] = -nom_x[3] + true_x[3];
   out_3524379171995049040[4] = -nom_x[4] + true_x[4];
   out_3524379171995049040[5] = -nom_x[5] + true_x[5];
   out_3524379171995049040[6] = -nom_x[6] + true_x[6];
   out_3524379171995049040[7] = -nom_x[7] + true_x[7];
   out_3524379171995049040[8] = -nom_x[8] + true_x[8];
   out_3524379171995049040[9] = -nom_x[9] + true_x[9];
   out_3524379171995049040[10] = -nom_x[10] + true_x[10];
   out_3524379171995049040[11] = -nom_x[11] + true_x[11];
   out_3524379171995049040[12] = -nom_x[12] + true_x[12];
   out_3524379171995049040[13] = -nom_x[13] + true_x[13];
   out_3524379171995049040[14] = -nom_x[14] + true_x[14];
   out_3524379171995049040[15] = -nom_x[15] + true_x[15];
   out_3524379171995049040[16] = -nom_x[16] + true_x[16];
   out_3524379171995049040[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_5998515527166999222) {
   out_5998515527166999222[0] = 1.0;
   out_5998515527166999222[1] = 0.0;
   out_5998515527166999222[2] = 0.0;
   out_5998515527166999222[3] = 0.0;
   out_5998515527166999222[4] = 0.0;
   out_5998515527166999222[5] = 0.0;
   out_5998515527166999222[6] = 0.0;
   out_5998515527166999222[7] = 0.0;
   out_5998515527166999222[8] = 0.0;
   out_5998515527166999222[9] = 0.0;
   out_5998515527166999222[10] = 0.0;
   out_5998515527166999222[11] = 0.0;
   out_5998515527166999222[12] = 0.0;
   out_5998515527166999222[13] = 0.0;
   out_5998515527166999222[14] = 0.0;
   out_5998515527166999222[15] = 0.0;
   out_5998515527166999222[16] = 0.0;
   out_5998515527166999222[17] = 0.0;
   out_5998515527166999222[18] = 0.0;
   out_5998515527166999222[19] = 1.0;
   out_5998515527166999222[20] = 0.0;
   out_5998515527166999222[21] = 0.0;
   out_5998515527166999222[22] = 0.0;
   out_5998515527166999222[23] = 0.0;
   out_5998515527166999222[24] = 0.0;
   out_5998515527166999222[25] = 0.0;
   out_5998515527166999222[26] = 0.0;
   out_5998515527166999222[27] = 0.0;
   out_5998515527166999222[28] = 0.0;
   out_5998515527166999222[29] = 0.0;
   out_5998515527166999222[30] = 0.0;
   out_5998515527166999222[31] = 0.0;
   out_5998515527166999222[32] = 0.0;
   out_5998515527166999222[33] = 0.0;
   out_5998515527166999222[34] = 0.0;
   out_5998515527166999222[35] = 0.0;
   out_5998515527166999222[36] = 0.0;
   out_5998515527166999222[37] = 0.0;
   out_5998515527166999222[38] = 1.0;
   out_5998515527166999222[39] = 0.0;
   out_5998515527166999222[40] = 0.0;
   out_5998515527166999222[41] = 0.0;
   out_5998515527166999222[42] = 0.0;
   out_5998515527166999222[43] = 0.0;
   out_5998515527166999222[44] = 0.0;
   out_5998515527166999222[45] = 0.0;
   out_5998515527166999222[46] = 0.0;
   out_5998515527166999222[47] = 0.0;
   out_5998515527166999222[48] = 0.0;
   out_5998515527166999222[49] = 0.0;
   out_5998515527166999222[50] = 0.0;
   out_5998515527166999222[51] = 0.0;
   out_5998515527166999222[52] = 0.0;
   out_5998515527166999222[53] = 0.0;
   out_5998515527166999222[54] = 0.0;
   out_5998515527166999222[55] = 0.0;
   out_5998515527166999222[56] = 0.0;
   out_5998515527166999222[57] = 1.0;
   out_5998515527166999222[58] = 0.0;
   out_5998515527166999222[59] = 0.0;
   out_5998515527166999222[60] = 0.0;
   out_5998515527166999222[61] = 0.0;
   out_5998515527166999222[62] = 0.0;
   out_5998515527166999222[63] = 0.0;
   out_5998515527166999222[64] = 0.0;
   out_5998515527166999222[65] = 0.0;
   out_5998515527166999222[66] = 0.0;
   out_5998515527166999222[67] = 0.0;
   out_5998515527166999222[68] = 0.0;
   out_5998515527166999222[69] = 0.0;
   out_5998515527166999222[70] = 0.0;
   out_5998515527166999222[71] = 0.0;
   out_5998515527166999222[72] = 0.0;
   out_5998515527166999222[73] = 0.0;
   out_5998515527166999222[74] = 0.0;
   out_5998515527166999222[75] = 0.0;
   out_5998515527166999222[76] = 1.0;
   out_5998515527166999222[77] = 0.0;
   out_5998515527166999222[78] = 0.0;
   out_5998515527166999222[79] = 0.0;
   out_5998515527166999222[80] = 0.0;
   out_5998515527166999222[81] = 0.0;
   out_5998515527166999222[82] = 0.0;
   out_5998515527166999222[83] = 0.0;
   out_5998515527166999222[84] = 0.0;
   out_5998515527166999222[85] = 0.0;
   out_5998515527166999222[86] = 0.0;
   out_5998515527166999222[87] = 0.0;
   out_5998515527166999222[88] = 0.0;
   out_5998515527166999222[89] = 0.0;
   out_5998515527166999222[90] = 0.0;
   out_5998515527166999222[91] = 0.0;
   out_5998515527166999222[92] = 0.0;
   out_5998515527166999222[93] = 0.0;
   out_5998515527166999222[94] = 0.0;
   out_5998515527166999222[95] = 1.0;
   out_5998515527166999222[96] = 0.0;
   out_5998515527166999222[97] = 0.0;
   out_5998515527166999222[98] = 0.0;
   out_5998515527166999222[99] = 0.0;
   out_5998515527166999222[100] = 0.0;
   out_5998515527166999222[101] = 0.0;
   out_5998515527166999222[102] = 0.0;
   out_5998515527166999222[103] = 0.0;
   out_5998515527166999222[104] = 0.0;
   out_5998515527166999222[105] = 0.0;
   out_5998515527166999222[106] = 0.0;
   out_5998515527166999222[107] = 0.0;
   out_5998515527166999222[108] = 0.0;
   out_5998515527166999222[109] = 0.0;
   out_5998515527166999222[110] = 0.0;
   out_5998515527166999222[111] = 0.0;
   out_5998515527166999222[112] = 0.0;
   out_5998515527166999222[113] = 0.0;
   out_5998515527166999222[114] = 1.0;
   out_5998515527166999222[115] = 0.0;
   out_5998515527166999222[116] = 0.0;
   out_5998515527166999222[117] = 0.0;
   out_5998515527166999222[118] = 0.0;
   out_5998515527166999222[119] = 0.0;
   out_5998515527166999222[120] = 0.0;
   out_5998515527166999222[121] = 0.0;
   out_5998515527166999222[122] = 0.0;
   out_5998515527166999222[123] = 0.0;
   out_5998515527166999222[124] = 0.0;
   out_5998515527166999222[125] = 0.0;
   out_5998515527166999222[126] = 0.0;
   out_5998515527166999222[127] = 0.0;
   out_5998515527166999222[128] = 0.0;
   out_5998515527166999222[129] = 0.0;
   out_5998515527166999222[130] = 0.0;
   out_5998515527166999222[131] = 0.0;
   out_5998515527166999222[132] = 0.0;
   out_5998515527166999222[133] = 1.0;
   out_5998515527166999222[134] = 0.0;
   out_5998515527166999222[135] = 0.0;
   out_5998515527166999222[136] = 0.0;
   out_5998515527166999222[137] = 0.0;
   out_5998515527166999222[138] = 0.0;
   out_5998515527166999222[139] = 0.0;
   out_5998515527166999222[140] = 0.0;
   out_5998515527166999222[141] = 0.0;
   out_5998515527166999222[142] = 0.0;
   out_5998515527166999222[143] = 0.0;
   out_5998515527166999222[144] = 0.0;
   out_5998515527166999222[145] = 0.0;
   out_5998515527166999222[146] = 0.0;
   out_5998515527166999222[147] = 0.0;
   out_5998515527166999222[148] = 0.0;
   out_5998515527166999222[149] = 0.0;
   out_5998515527166999222[150] = 0.0;
   out_5998515527166999222[151] = 0.0;
   out_5998515527166999222[152] = 1.0;
   out_5998515527166999222[153] = 0.0;
   out_5998515527166999222[154] = 0.0;
   out_5998515527166999222[155] = 0.0;
   out_5998515527166999222[156] = 0.0;
   out_5998515527166999222[157] = 0.0;
   out_5998515527166999222[158] = 0.0;
   out_5998515527166999222[159] = 0.0;
   out_5998515527166999222[160] = 0.0;
   out_5998515527166999222[161] = 0.0;
   out_5998515527166999222[162] = 0.0;
   out_5998515527166999222[163] = 0.0;
   out_5998515527166999222[164] = 0.0;
   out_5998515527166999222[165] = 0.0;
   out_5998515527166999222[166] = 0.0;
   out_5998515527166999222[167] = 0.0;
   out_5998515527166999222[168] = 0.0;
   out_5998515527166999222[169] = 0.0;
   out_5998515527166999222[170] = 0.0;
   out_5998515527166999222[171] = 1.0;
   out_5998515527166999222[172] = 0.0;
   out_5998515527166999222[173] = 0.0;
   out_5998515527166999222[174] = 0.0;
   out_5998515527166999222[175] = 0.0;
   out_5998515527166999222[176] = 0.0;
   out_5998515527166999222[177] = 0.0;
   out_5998515527166999222[178] = 0.0;
   out_5998515527166999222[179] = 0.0;
   out_5998515527166999222[180] = 0.0;
   out_5998515527166999222[181] = 0.0;
   out_5998515527166999222[182] = 0.0;
   out_5998515527166999222[183] = 0.0;
   out_5998515527166999222[184] = 0.0;
   out_5998515527166999222[185] = 0.0;
   out_5998515527166999222[186] = 0.0;
   out_5998515527166999222[187] = 0.0;
   out_5998515527166999222[188] = 0.0;
   out_5998515527166999222[189] = 0.0;
   out_5998515527166999222[190] = 1.0;
   out_5998515527166999222[191] = 0.0;
   out_5998515527166999222[192] = 0.0;
   out_5998515527166999222[193] = 0.0;
   out_5998515527166999222[194] = 0.0;
   out_5998515527166999222[195] = 0.0;
   out_5998515527166999222[196] = 0.0;
   out_5998515527166999222[197] = 0.0;
   out_5998515527166999222[198] = 0.0;
   out_5998515527166999222[199] = 0.0;
   out_5998515527166999222[200] = 0.0;
   out_5998515527166999222[201] = 0.0;
   out_5998515527166999222[202] = 0.0;
   out_5998515527166999222[203] = 0.0;
   out_5998515527166999222[204] = 0.0;
   out_5998515527166999222[205] = 0.0;
   out_5998515527166999222[206] = 0.0;
   out_5998515527166999222[207] = 0.0;
   out_5998515527166999222[208] = 0.0;
   out_5998515527166999222[209] = 1.0;
   out_5998515527166999222[210] = 0.0;
   out_5998515527166999222[211] = 0.0;
   out_5998515527166999222[212] = 0.0;
   out_5998515527166999222[213] = 0.0;
   out_5998515527166999222[214] = 0.0;
   out_5998515527166999222[215] = 0.0;
   out_5998515527166999222[216] = 0.0;
   out_5998515527166999222[217] = 0.0;
   out_5998515527166999222[218] = 0.0;
   out_5998515527166999222[219] = 0.0;
   out_5998515527166999222[220] = 0.0;
   out_5998515527166999222[221] = 0.0;
   out_5998515527166999222[222] = 0.0;
   out_5998515527166999222[223] = 0.0;
   out_5998515527166999222[224] = 0.0;
   out_5998515527166999222[225] = 0.0;
   out_5998515527166999222[226] = 0.0;
   out_5998515527166999222[227] = 0.0;
   out_5998515527166999222[228] = 1.0;
   out_5998515527166999222[229] = 0.0;
   out_5998515527166999222[230] = 0.0;
   out_5998515527166999222[231] = 0.0;
   out_5998515527166999222[232] = 0.0;
   out_5998515527166999222[233] = 0.0;
   out_5998515527166999222[234] = 0.0;
   out_5998515527166999222[235] = 0.0;
   out_5998515527166999222[236] = 0.0;
   out_5998515527166999222[237] = 0.0;
   out_5998515527166999222[238] = 0.0;
   out_5998515527166999222[239] = 0.0;
   out_5998515527166999222[240] = 0.0;
   out_5998515527166999222[241] = 0.0;
   out_5998515527166999222[242] = 0.0;
   out_5998515527166999222[243] = 0.0;
   out_5998515527166999222[244] = 0.0;
   out_5998515527166999222[245] = 0.0;
   out_5998515527166999222[246] = 0.0;
   out_5998515527166999222[247] = 1.0;
   out_5998515527166999222[248] = 0.0;
   out_5998515527166999222[249] = 0.0;
   out_5998515527166999222[250] = 0.0;
   out_5998515527166999222[251] = 0.0;
   out_5998515527166999222[252] = 0.0;
   out_5998515527166999222[253] = 0.0;
   out_5998515527166999222[254] = 0.0;
   out_5998515527166999222[255] = 0.0;
   out_5998515527166999222[256] = 0.0;
   out_5998515527166999222[257] = 0.0;
   out_5998515527166999222[258] = 0.0;
   out_5998515527166999222[259] = 0.0;
   out_5998515527166999222[260] = 0.0;
   out_5998515527166999222[261] = 0.0;
   out_5998515527166999222[262] = 0.0;
   out_5998515527166999222[263] = 0.0;
   out_5998515527166999222[264] = 0.0;
   out_5998515527166999222[265] = 0.0;
   out_5998515527166999222[266] = 1.0;
   out_5998515527166999222[267] = 0.0;
   out_5998515527166999222[268] = 0.0;
   out_5998515527166999222[269] = 0.0;
   out_5998515527166999222[270] = 0.0;
   out_5998515527166999222[271] = 0.0;
   out_5998515527166999222[272] = 0.0;
   out_5998515527166999222[273] = 0.0;
   out_5998515527166999222[274] = 0.0;
   out_5998515527166999222[275] = 0.0;
   out_5998515527166999222[276] = 0.0;
   out_5998515527166999222[277] = 0.0;
   out_5998515527166999222[278] = 0.0;
   out_5998515527166999222[279] = 0.0;
   out_5998515527166999222[280] = 0.0;
   out_5998515527166999222[281] = 0.0;
   out_5998515527166999222[282] = 0.0;
   out_5998515527166999222[283] = 0.0;
   out_5998515527166999222[284] = 0.0;
   out_5998515527166999222[285] = 1.0;
   out_5998515527166999222[286] = 0.0;
   out_5998515527166999222[287] = 0.0;
   out_5998515527166999222[288] = 0.0;
   out_5998515527166999222[289] = 0.0;
   out_5998515527166999222[290] = 0.0;
   out_5998515527166999222[291] = 0.0;
   out_5998515527166999222[292] = 0.0;
   out_5998515527166999222[293] = 0.0;
   out_5998515527166999222[294] = 0.0;
   out_5998515527166999222[295] = 0.0;
   out_5998515527166999222[296] = 0.0;
   out_5998515527166999222[297] = 0.0;
   out_5998515527166999222[298] = 0.0;
   out_5998515527166999222[299] = 0.0;
   out_5998515527166999222[300] = 0.0;
   out_5998515527166999222[301] = 0.0;
   out_5998515527166999222[302] = 0.0;
   out_5998515527166999222[303] = 0.0;
   out_5998515527166999222[304] = 1.0;
   out_5998515527166999222[305] = 0.0;
   out_5998515527166999222[306] = 0.0;
   out_5998515527166999222[307] = 0.0;
   out_5998515527166999222[308] = 0.0;
   out_5998515527166999222[309] = 0.0;
   out_5998515527166999222[310] = 0.0;
   out_5998515527166999222[311] = 0.0;
   out_5998515527166999222[312] = 0.0;
   out_5998515527166999222[313] = 0.0;
   out_5998515527166999222[314] = 0.0;
   out_5998515527166999222[315] = 0.0;
   out_5998515527166999222[316] = 0.0;
   out_5998515527166999222[317] = 0.0;
   out_5998515527166999222[318] = 0.0;
   out_5998515527166999222[319] = 0.0;
   out_5998515527166999222[320] = 0.0;
   out_5998515527166999222[321] = 0.0;
   out_5998515527166999222[322] = 0.0;
   out_5998515527166999222[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_1540423318167925700) {
   out_1540423318167925700[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_1540423318167925700[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_1540423318167925700[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_1540423318167925700[3] = dt*state[12] + state[3];
   out_1540423318167925700[4] = dt*state[13] + state[4];
   out_1540423318167925700[5] = dt*state[14] + state[5];
   out_1540423318167925700[6] = state[6];
   out_1540423318167925700[7] = state[7];
   out_1540423318167925700[8] = state[8];
   out_1540423318167925700[9] = state[9];
   out_1540423318167925700[10] = state[10];
   out_1540423318167925700[11] = state[11];
   out_1540423318167925700[12] = state[12];
   out_1540423318167925700[13] = state[13];
   out_1540423318167925700[14] = state[14];
   out_1540423318167925700[15] = state[15];
   out_1540423318167925700[16] = state[16];
   out_1540423318167925700[17] = state[17];
}
void F_fun(double *state, double dt, double *out_3981966771709234907) {
   out_3981966771709234907[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3981966771709234907[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3981966771709234907[2] = 0;
   out_3981966771709234907[3] = 0;
   out_3981966771709234907[4] = 0;
   out_3981966771709234907[5] = 0;
   out_3981966771709234907[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3981966771709234907[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3981966771709234907[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3981966771709234907[9] = 0;
   out_3981966771709234907[10] = 0;
   out_3981966771709234907[11] = 0;
   out_3981966771709234907[12] = 0;
   out_3981966771709234907[13] = 0;
   out_3981966771709234907[14] = 0;
   out_3981966771709234907[15] = 0;
   out_3981966771709234907[16] = 0;
   out_3981966771709234907[17] = 0;
   out_3981966771709234907[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3981966771709234907[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3981966771709234907[20] = 0;
   out_3981966771709234907[21] = 0;
   out_3981966771709234907[22] = 0;
   out_3981966771709234907[23] = 0;
   out_3981966771709234907[24] = 0;
   out_3981966771709234907[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3981966771709234907[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3981966771709234907[27] = 0;
   out_3981966771709234907[28] = 0;
   out_3981966771709234907[29] = 0;
   out_3981966771709234907[30] = 0;
   out_3981966771709234907[31] = 0;
   out_3981966771709234907[32] = 0;
   out_3981966771709234907[33] = 0;
   out_3981966771709234907[34] = 0;
   out_3981966771709234907[35] = 0;
   out_3981966771709234907[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3981966771709234907[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3981966771709234907[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3981966771709234907[39] = 0;
   out_3981966771709234907[40] = 0;
   out_3981966771709234907[41] = 0;
   out_3981966771709234907[42] = 0;
   out_3981966771709234907[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3981966771709234907[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3981966771709234907[45] = 0;
   out_3981966771709234907[46] = 0;
   out_3981966771709234907[47] = 0;
   out_3981966771709234907[48] = 0;
   out_3981966771709234907[49] = 0;
   out_3981966771709234907[50] = 0;
   out_3981966771709234907[51] = 0;
   out_3981966771709234907[52] = 0;
   out_3981966771709234907[53] = 0;
   out_3981966771709234907[54] = 0;
   out_3981966771709234907[55] = 0;
   out_3981966771709234907[56] = 0;
   out_3981966771709234907[57] = 1;
   out_3981966771709234907[58] = 0;
   out_3981966771709234907[59] = 0;
   out_3981966771709234907[60] = 0;
   out_3981966771709234907[61] = 0;
   out_3981966771709234907[62] = 0;
   out_3981966771709234907[63] = 0;
   out_3981966771709234907[64] = 0;
   out_3981966771709234907[65] = 0;
   out_3981966771709234907[66] = dt;
   out_3981966771709234907[67] = 0;
   out_3981966771709234907[68] = 0;
   out_3981966771709234907[69] = 0;
   out_3981966771709234907[70] = 0;
   out_3981966771709234907[71] = 0;
   out_3981966771709234907[72] = 0;
   out_3981966771709234907[73] = 0;
   out_3981966771709234907[74] = 0;
   out_3981966771709234907[75] = 0;
   out_3981966771709234907[76] = 1;
   out_3981966771709234907[77] = 0;
   out_3981966771709234907[78] = 0;
   out_3981966771709234907[79] = 0;
   out_3981966771709234907[80] = 0;
   out_3981966771709234907[81] = 0;
   out_3981966771709234907[82] = 0;
   out_3981966771709234907[83] = 0;
   out_3981966771709234907[84] = 0;
   out_3981966771709234907[85] = dt;
   out_3981966771709234907[86] = 0;
   out_3981966771709234907[87] = 0;
   out_3981966771709234907[88] = 0;
   out_3981966771709234907[89] = 0;
   out_3981966771709234907[90] = 0;
   out_3981966771709234907[91] = 0;
   out_3981966771709234907[92] = 0;
   out_3981966771709234907[93] = 0;
   out_3981966771709234907[94] = 0;
   out_3981966771709234907[95] = 1;
   out_3981966771709234907[96] = 0;
   out_3981966771709234907[97] = 0;
   out_3981966771709234907[98] = 0;
   out_3981966771709234907[99] = 0;
   out_3981966771709234907[100] = 0;
   out_3981966771709234907[101] = 0;
   out_3981966771709234907[102] = 0;
   out_3981966771709234907[103] = 0;
   out_3981966771709234907[104] = dt;
   out_3981966771709234907[105] = 0;
   out_3981966771709234907[106] = 0;
   out_3981966771709234907[107] = 0;
   out_3981966771709234907[108] = 0;
   out_3981966771709234907[109] = 0;
   out_3981966771709234907[110] = 0;
   out_3981966771709234907[111] = 0;
   out_3981966771709234907[112] = 0;
   out_3981966771709234907[113] = 0;
   out_3981966771709234907[114] = 1;
   out_3981966771709234907[115] = 0;
   out_3981966771709234907[116] = 0;
   out_3981966771709234907[117] = 0;
   out_3981966771709234907[118] = 0;
   out_3981966771709234907[119] = 0;
   out_3981966771709234907[120] = 0;
   out_3981966771709234907[121] = 0;
   out_3981966771709234907[122] = 0;
   out_3981966771709234907[123] = 0;
   out_3981966771709234907[124] = 0;
   out_3981966771709234907[125] = 0;
   out_3981966771709234907[126] = 0;
   out_3981966771709234907[127] = 0;
   out_3981966771709234907[128] = 0;
   out_3981966771709234907[129] = 0;
   out_3981966771709234907[130] = 0;
   out_3981966771709234907[131] = 0;
   out_3981966771709234907[132] = 0;
   out_3981966771709234907[133] = 1;
   out_3981966771709234907[134] = 0;
   out_3981966771709234907[135] = 0;
   out_3981966771709234907[136] = 0;
   out_3981966771709234907[137] = 0;
   out_3981966771709234907[138] = 0;
   out_3981966771709234907[139] = 0;
   out_3981966771709234907[140] = 0;
   out_3981966771709234907[141] = 0;
   out_3981966771709234907[142] = 0;
   out_3981966771709234907[143] = 0;
   out_3981966771709234907[144] = 0;
   out_3981966771709234907[145] = 0;
   out_3981966771709234907[146] = 0;
   out_3981966771709234907[147] = 0;
   out_3981966771709234907[148] = 0;
   out_3981966771709234907[149] = 0;
   out_3981966771709234907[150] = 0;
   out_3981966771709234907[151] = 0;
   out_3981966771709234907[152] = 1;
   out_3981966771709234907[153] = 0;
   out_3981966771709234907[154] = 0;
   out_3981966771709234907[155] = 0;
   out_3981966771709234907[156] = 0;
   out_3981966771709234907[157] = 0;
   out_3981966771709234907[158] = 0;
   out_3981966771709234907[159] = 0;
   out_3981966771709234907[160] = 0;
   out_3981966771709234907[161] = 0;
   out_3981966771709234907[162] = 0;
   out_3981966771709234907[163] = 0;
   out_3981966771709234907[164] = 0;
   out_3981966771709234907[165] = 0;
   out_3981966771709234907[166] = 0;
   out_3981966771709234907[167] = 0;
   out_3981966771709234907[168] = 0;
   out_3981966771709234907[169] = 0;
   out_3981966771709234907[170] = 0;
   out_3981966771709234907[171] = 1;
   out_3981966771709234907[172] = 0;
   out_3981966771709234907[173] = 0;
   out_3981966771709234907[174] = 0;
   out_3981966771709234907[175] = 0;
   out_3981966771709234907[176] = 0;
   out_3981966771709234907[177] = 0;
   out_3981966771709234907[178] = 0;
   out_3981966771709234907[179] = 0;
   out_3981966771709234907[180] = 0;
   out_3981966771709234907[181] = 0;
   out_3981966771709234907[182] = 0;
   out_3981966771709234907[183] = 0;
   out_3981966771709234907[184] = 0;
   out_3981966771709234907[185] = 0;
   out_3981966771709234907[186] = 0;
   out_3981966771709234907[187] = 0;
   out_3981966771709234907[188] = 0;
   out_3981966771709234907[189] = 0;
   out_3981966771709234907[190] = 1;
   out_3981966771709234907[191] = 0;
   out_3981966771709234907[192] = 0;
   out_3981966771709234907[193] = 0;
   out_3981966771709234907[194] = 0;
   out_3981966771709234907[195] = 0;
   out_3981966771709234907[196] = 0;
   out_3981966771709234907[197] = 0;
   out_3981966771709234907[198] = 0;
   out_3981966771709234907[199] = 0;
   out_3981966771709234907[200] = 0;
   out_3981966771709234907[201] = 0;
   out_3981966771709234907[202] = 0;
   out_3981966771709234907[203] = 0;
   out_3981966771709234907[204] = 0;
   out_3981966771709234907[205] = 0;
   out_3981966771709234907[206] = 0;
   out_3981966771709234907[207] = 0;
   out_3981966771709234907[208] = 0;
   out_3981966771709234907[209] = 1;
   out_3981966771709234907[210] = 0;
   out_3981966771709234907[211] = 0;
   out_3981966771709234907[212] = 0;
   out_3981966771709234907[213] = 0;
   out_3981966771709234907[214] = 0;
   out_3981966771709234907[215] = 0;
   out_3981966771709234907[216] = 0;
   out_3981966771709234907[217] = 0;
   out_3981966771709234907[218] = 0;
   out_3981966771709234907[219] = 0;
   out_3981966771709234907[220] = 0;
   out_3981966771709234907[221] = 0;
   out_3981966771709234907[222] = 0;
   out_3981966771709234907[223] = 0;
   out_3981966771709234907[224] = 0;
   out_3981966771709234907[225] = 0;
   out_3981966771709234907[226] = 0;
   out_3981966771709234907[227] = 0;
   out_3981966771709234907[228] = 1;
   out_3981966771709234907[229] = 0;
   out_3981966771709234907[230] = 0;
   out_3981966771709234907[231] = 0;
   out_3981966771709234907[232] = 0;
   out_3981966771709234907[233] = 0;
   out_3981966771709234907[234] = 0;
   out_3981966771709234907[235] = 0;
   out_3981966771709234907[236] = 0;
   out_3981966771709234907[237] = 0;
   out_3981966771709234907[238] = 0;
   out_3981966771709234907[239] = 0;
   out_3981966771709234907[240] = 0;
   out_3981966771709234907[241] = 0;
   out_3981966771709234907[242] = 0;
   out_3981966771709234907[243] = 0;
   out_3981966771709234907[244] = 0;
   out_3981966771709234907[245] = 0;
   out_3981966771709234907[246] = 0;
   out_3981966771709234907[247] = 1;
   out_3981966771709234907[248] = 0;
   out_3981966771709234907[249] = 0;
   out_3981966771709234907[250] = 0;
   out_3981966771709234907[251] = 0;
   out_3981966771709234907[252] = 0;
   out_3981966771709234907[253] = 0;
   out_3981966771709234907[254] = 0;
   out_3981966771709234907[255] = 0;
   out_3981966771709234907[256] = 0;
   out_3981966771709234907[257] = 0;
   out_3981966771709234907[258] = 0;
   out_3981966771709234907[259] = 0;
   out_3981966771709234907[260] = 0;
   out_3981966771709234907[261] = 0;
   out_3981966771709234907[262] = 0;
   out_3981966771709234907[263] = 0;
   out_3981966771709234907[264] = 0;
   out_3981966771709234907[265] = 0;
   out_3981966771709234907[266] = 1;
   out_3981966771709234907[267] = 0;
   out_3981966771709234907[268] = 0;
   out_3981966771709234907[269] = 0;
   out_3981966771709234907[270] = 0;
   out_3981966771709234907[271] = 0;
   out_3981966771709234907[272] = 0;
   out_3981966771709234907[273] = 0;
   out_3981966771709234907[274] = 0;
   out_3981966771709234907[275] = 0;
   out_3981966771709234907[276] = 0;
   out_3981966771709234907[277] = 0;
   out_3981966771709234907[278] = 0;
   out_3981966771709234907[279] = 0;
   out_3981966771709234907[280] = 0;
   out_3981966771709234907[281] = 0;
   out_3981966771709234907[282] = 0;
   out_3981966771709234907[283] = 0;
   out_3981966771709234907[284] = 0;
   out_3981966771709234907[285] = 1;
   out_3981966771709234907[286] = 0;
   out_3981966771709234907[287] = 0;
   out_3981966771709234907[288] = 0;
   out_3981966771709234907[289] = 0;
   out_3981966771709234907[290] = 0;
   out_3981966771709234907[291] = 0;
   out_3981966771709234907[292] = 0;
   out_3981966771709234907[293] = 0;
   out_3981966771709234907[294] = 0;
   out_3981966771709234907[295] = 0;
   out_3981966771709234907[296] = 0;
   out_3981966771709234907[297] = 0;
   out_3981966771709234907[298] = 0;
   out_3981966771709234907[299] = 0;
   out_3981966771709234907[300] = 0;
   out_3981966771709234907[301] = 0;
   out_3981966771709234907[302] = 0;
   out_3981966771709234907[303] = 0;
   out_3981966771709234907[304] = 1;
   out_3981966771709234907[305] = 0;
   out_3981966771709234907[306] = 0;
   out_3981966771709234907[307] = 0;
   out_3981966771709234907[308] = 0;
   out_3981966771709234907[309] = 0;
   out_3981966771709234907[310] = 0;
   out_3981966771709234907[311] = 0;
   out_3981966771709234907[312] = 0;
   out_3981966771709234907[313] = 0;
   out_3981966771709234907[314] = 0;
   out_3981966771709234907[315] = 0;
   out_3981966771709234907[316] = 0;
   out_3981966771709234907[317] = 0;
   out_3981966771709234907[318] = 0;
   out_3981966771709234907[319] = 0;
   out_3981966771709234907[320] = 0;
   out_3981966771709234907[321] = 0;
   out_3981966771709234907[322] = 0;
   out_3981966771709234907[323] = 1;
}
void h_4(double *state, double *unused, double *out_192795718153199337) {
   out_192795718153199337[0] = state[6] + state[9];
   out_192795718153199337[1] = state[7] + state[10];
   out_192795718153199337[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_6600146739790593673) {
   out_6600146739790593673[0] = 0;
   out_6600146739790593673[1] = 0;
   out_6600146739790593673[2] = 0;
   out_6600146739790593673[3] = 0;
   out_6600146739790593673[4] = 0;
   out_6600146739790593673[5] = 0;
   out_6600146739790593673[6] = 1;
   out_6600146739790593673[7] = 0;
   out_6600146739790593673[8] = 0;
   out_6600146739790593673[9] = 1;
   out_6600146739790593673[10] = 0;
   out_6600146739790593673[11] = 0;
   out_6600146739790593673[12] = 0;
   out_6600146739790593673[13] = 0;
   out_6600146739790593673[14] = 0;
   out_6600146739790593673[15] = 0;
   out_6600146739790593673[16] = 0;
   out_6600146739790593673[17] = 0;
   out_6600146739790593673[18] = 0;
   out_6600146739790593673[19] = 0;
   out_6600146739790593673[20] = 0;
   out_6600146739790593673[21] = 0;
   out_6600146739790593673[22] = 0;
   out_6600146739790593673[23] = 0;
   out_6600146739790593673[24] = 0;
   out_6600146739790593673[25] = 1;
   out_6600146739790593673[26] = 0;
   out_6600146739790593673[27] = 0;
   out_6600146739790593673[28] = 1;
   out_6600146739790593673[29] = 0;
   out_6600146739790593673[30] = 0;
   out_6600146739790593673[31] = 0;
   out_6600146739790593673[32] = 0;
   out_6600146739790593673[33] = 0;
   out_6600146739790593673[34] = 0;
   out_6600146739790593673[35] = 0;
   out_6600146739790593673[36] = 0;
   out_6600146739790593673[37] = 0;
   out_6600146739790593673[38] = 0;
   out_6600146739790593673[39] = 0;
   out_6600146739790593673[40] = 0;
   out_6600146739790593673[41] = 0;
   out_6600146739790593673[42] = 0;
   out_6600146739790593673[43] = 0;
   out_6600146739790593673[44] = 1;
   out_6600146739790593673[45] = 0;
   out_6600146739790593673[46] = 0;
   out_6600146739790593673[47] = 1;
   out_6600146739790593673[48] = 0;
   out_6600146739790593673[49] = 0;
   out_6600146739790593673[50] = 0;
   out_6600146739790593673[51] = 0;
   out_6600146739790593673[52] = 0;
   out_6600146739790593673[53] = 0;
}
void h_10(double *state, double *unused, double *out_4476636880714142997) {
   out_4476636880714142997[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_4476636880714142997[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_4476636880714142997[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_4705614041147092491) {
   out_4705614041147092491[0] = 0;
   out_4705614041147092491[1] = 9.8100000000000005*cos(state[1]);
   out_4705614041147092491[2] = 0;
   out_4705614041147092491[3] = 0;
   out_4705614041147092491[4] = -state[8];
   out_4705614041147092491[5] = state[7];
   out_4705614041147092491[6] = 0;
   out_4705614041147092491[7] = state[5];
   out_4705614041147092491[8] = -state[4];
   out_4705614041147092491[9] = 0;
   out_4705614041147092491[10] = 0;
   out_4705614041147092491[11] = 0;
   out_4705614041147092491[12] = 1;
   out_4705614041147092491[13] = 0;
   out_4705614041147092491[14] = 0;
   out_4705614041147092491[15] = 1;
   out_4705614041147092491[16] = 0;
   out_4705614041147092491[17] = 0;
   out_4705614041147092491[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_4705614041147092491[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_4705614041147092491[20] = 0;
   out_4705614041147092491[21] = state[8];
   out_4705614041147092491[22] = 0;
   out_4705614041147092491[23] = -state[6];
   out_4705614041147092491[24] = -state[5];
   out_4705614041147092491[25] = 0;
   out_4705614041147092491[26] = state[3];
   out_4705614041147092491[27] = 0;
   out_4705614041147092491[28] = 0;
   out_4705614041147092491[29] = 0;
   out_4705614041147092491[30] = 0;
   out_4705614041147092491[31] = 1;
   out_4705614041147092491[32] = 0;
   out_4705614041147092491[33] = 0;
   out_4705614041147092491[34] = 1;
   out_4705614041147092491[35] = 0;
   out_4705614041147092491[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_4705614041147092491[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_4705614041147092491[38] = 0;
   out_4705614041147092491[39] = -state[7];
   out_4705614041147092491[40] = state[6];
   out_4705614041147092491[41] = 0;
   out_4705614041147092491[42] = state[4];
   out_4705614041147092491[43] = -state[3];
   out_4705614041147092491[44] = 0;
   out_4705614041147092491[45] = 0;
   out_4705614041147092491[46] = 0;
   out_4705614041147092491[47] = 0;
   out_4705614041147092491[48] = 0;
   out_4705614041147092491[49] = 0;
   out_4705614041147092491[50] = 1;
   out_4705614041147092491[51] = 0;
   out_4705614041147092491[52] = 0;
   out_4705614041147092491[53] = 1;
}
void h_13(double *state, double *unused, double *out_8191018793011151099) {
   out_8191018793011151099[0] = state[3];
   out_8191018793011151099[1] = state[4];
   out_8191018793011151099[2] = state[5];
}
void H_13(double *state, double *unused, double *out_8634323508586625142) {
   out_8634323508586625142[0] = 0;
   out_8634323508586625142[1] = 0;
   out_8634323508586625142[2] = 0;
   out_8634323508586625142[3] = 1;
   out_8634323508586625142[4] = 0;
   out_8634323508586625142[5] = 0;
   out_8634323508586625142[6] = 0;
   out_8634323508586625142[7] = 0;
   out_8634323508586625142[8] = 0;
   out_8634323508586625142[9] = 0;
   out_8634323508586625142[10] = 0;
   out_8634323508586625142[11] = 0;
   out_8634323508586625142[12] = 0;
   out_8634323508586625142[13] = 0;
   out_8634323508586625142[14] = 0;
   out_8634323508586625142[15] = 0;
   out_8634323508586625142[16] = 0;
   out_8634323508586625142[17] = 0;
   out_8634323508586625142[18] = 0;
   out_8634323508586625142[19] = 0;
   out_8634323508586625142[20] = 0;
   out_8634323508586625142[21] = 0;
   out_8634323508586625142[22] = 1;
   out_8634323508586625142[23] = 0;
   out_8634323508586625142[24] = 0;
   out_8634323508586625142[25] = 0;
   out_8634323508586625142[26] = 0;
   out_8634323508586625142[27] = 0;
   out_8634323508586625142[28] = 0;
   out_8634323508586625142[29] = 0;
   out_8634323508586625142[30] = 0;
   out_8634323508586625142[31] = 0;
   out_8634323508586625142[32] = 0;
   out_8634323508586625142[33] = 0;
   out_8634323508586625142[34] = 0;
   out_8634323508586625142[35] = 0;
   out_8634323508586625142[36] = 0;
   out_8634323508586625142[37] = 0;
   out_8634323508586625142[38] = 0;
   out_8634323508586625142[39] = 0;
   out_8634323508586625142[40] = 0;
   out_8634323508586625142[41] = 1;
   out_8634323508586625142[42] = 0;
   out_8634323508586625142[43] = 0;
   out_8634323508586625142[44] = 0;
   out_8634323508586625142[45] = 0;
   out_8634323508586625142[46] = 0;
   out_8634323508586625142[47] = 0;
   out_8634323508586625142[48] = 0;
   out_8634323508586625142[49] = 0;
   out_8634323508586625142[50] = 0;
   out_8634323508586625142[51] = 0;
   out_8634323508586625142[52] = 0;
   out_8634323508586625142[53] = 0;
}
void h_14(double *state, double *unused, double *out_6346125666240629171) {
   out_6346125666240629171[0] = state[6];
   out_6346125666240629171[1] = state[7];
   out_6346125666240629171[2] = state[8];
}
void H_14(double *state, double *unused, double *out_7883356477579473414) {
   out_7883356477579473414[0] = 0;
   out_7883356477579473414[1] = 0;
   out_7883356477579473414[2] = 0;
   out_7883356477579473414[3] = 0;
   out_7883356477579473414[4] = 0;
   out_7883356477579473414[5] = 0;
   out_7883356477579473414[6] = 1;
   out_7883356477579473414[7] = 0;
   out_7883356477579473414[8] = 0;
   out_7883356477579473414[9] = 0;
   out_7883356477579473414[10] = 0;
   out_7883356477579473414[11] = 0;
   out_7883356477579473414[12] = 0;
   out_7883356477579473414[13] = 0;
   out_7883356477579473414[14] = 0;
   out_7883356477579473414[15] = 0;
   out_7883356477579473414[16] = 0;
   out_7883356477579473414[17] = 0;
   out_7883356477579473414[18] = 0;
   out_7883356477579473414[19] = 0;
   out_7883356477579473414[20] = 0;
   out_7883356477579473414[21] = 0;
   out_7883356477579473414[22] = 0;
   out_7883356477579473414[23] = 0;
   out_7883356477579473414[24] = 0;
   out_7883356477579473414[25] = 1;
   out_7883356477579473414[26] = 0;
   out_7883356477579473414[27] = 0;
   out_7883356477579473414[28] = 0;
   out_7883356477579473414[29] = 0;
   out_7883356477579473414[30] = 0;
   out_7883356477579473414[31] = 0;
   out_7883356477579473414[32] = 0;
   out_7883356477579473414[33] = 0;
   out_7883356477579473414[34] = 0;
   out_7883356477579473414[35] = 0;
   out_7883356477579473414[36] = 0;
   out_7883356477579473414[37] = 0;
   out_7883356477579473414[38] = 0;
   out_7883356477579473414[39] = 0;
   out_7883356477579473414[40] = 0;
   out_7883356477579473414[41] = 0;
   out_7883356477579473414[42] = 0;
   out_7883356477579473414[43] = 0;
   out_7883356477579473414[44] = 1;
   out_7883356477579473414[45] = 0;
   out_7883356477579473414[46] = 0;
   out_7883356477579473414[47] = 0;
   out_7883356477579473414[48] = 0;
   out_7883356477579473414[49] = 0;
   out_7883356477579473414[50] = 0;
   out_7883356477579473414[51] = 0;
   out_7883356477579473414[52] = 0;
   out_7883356477579473414[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_2525054476995030214) {
  err_fun(nom_x, delta_x, out_2525054476995030214);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_3524379171995049040) {
  inv_err_fun(nom_x, true_x, out_3524379171995049040);
}
void pose_H_mod_fun(double *state, double *out_5998515527166999222) {
  H_mod_fun(state, out_5998515527166999222);
}
void pose_f_fun(double *state, double dt, double *out_1540423318167925700) {
  f_fun(state,  dt, out_1540423318167925700);
}
void pose_F_fun(double *state, double dt, double *out_3981966771709234907) {
  F_fun(state,  dt, out_3981966771709234907);
}
void pose_h_4(double *state, double *unused, double *out_192795718153199337) {
  h_4(state, unused, out_192795718153199337);
}
void pose_H_4(double *state, double *unused, double *out_6600146739790593673) {
  H_4(state, unused, out_6600146739790593673);
}
void pose_h_10(double *state, double *unused, double *out_4476636880714142997) {
  h_10(state, unused, out_4476636880714142997);
}
void pose_H_10(double *state, double *unused, double *out_4705614041147092491) {
  H_10(state, unused, out_4705614041147092491);
}
void pose_h_13(double *state, double *unused, double *out_8191018793011151099) {
  h_13(state, unused, out_8191018793011151099);
}
void pose_H_13(double *state, double *unused, double *out_8634323508586625142) {
  H_13(state, unused, out_8634323508586625142);
}
void pose_h_14(double *state, double *unused, double *out_6346125666240629171) {
  h_14(state, unused, out_6346125666240629171);
}
void pose_H_14(double *state, double *unused, double *out_7883356477579473414) {
  H_14(state, unused, out_7883356477579473414);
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
