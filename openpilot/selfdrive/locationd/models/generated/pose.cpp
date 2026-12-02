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
void err_fun(double *nom_x, double *delta_x, double *out_7358966372461207973) {
   out_7358966372461207973[0] = delta_x[0] + nom_x[0];
   out_7358966372461207973[1] = delta_x[1] + nom_x[1];
   out_7358966372461207973[2] = delta_x[2] + nom_x[2];
   out_7358966372461207973[3] = delta_x[3] + nom_x[3];
   out_7358966372461207973[4] = delta_x[4] + nom_x[4];
   out_7358966372461207973[5] = delta_x[5] + nom_x[5];
   out_7358966372461207973[6] = delta_x[6] + nom_x[6];
   out_7358966372461207973[7] = delta_x[7] + nom_x[7];
   out_7358966372461207973[8] = delta_x[8] + nom_x[8];
   out_7358966372461207973[9] = delta_x[9] + nom_x[9];
   out_7358966372461207973[10] = delta_x[10] + nom_x[10];
   out_7358966372461207973[11] = delta_x[11] + nom_x[11];
   out_7358966372461207973[12] = delta_x[12] + nom_x[12];
   out_7358966372461207973[13] = delta_x[13] + nom_x[13];
   out_7358966372461207973[14] = delta_x[14] + nom_x[14];
   out_7358966372461207973[15] = delta_x[15] + nom_x[15];
   out_7358966372461207973[16] = delta_x[16] + nom_x[16];
   out_7358966372461207973[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_6312984371750486880) {
   out_6312984371750486880[0] = -nom_x[0] + true_x[0];
   out_6312984371750486880[1] = -nom_x[1] + true_x[1];
   out_6312984371750486880[2] = -nom_x[2] + true_x[2];
   out_6312984371750486880[3] = -nom_x[3] + true_x[3];
   out_6312984371750486880[4] = -nom_x[4] + true_x[4];
   out_6312984371750486880[5] = -nom_x[5] + true_x[5];
   out_6312984371750486880[6] = -nom_x[6] + true_x[6];
   out_6312984371750486880[7] = -nom_x[7] + true_x[7];
   out_6312984371750486880[8] = -nom_x[8] + true_x[8];
   out_6312984371750486880[9] = -nom_x[9] + true_x[9];
   out_6312984371750486880[10] = -nom_x[10] + true_x[10];
   out_6312984371750486880[11] = -nom_x[11] + true_x[11];
   out_6312984371750486880[12] = -nom_x[12] + true_x[12];
   out_6312984371750486880[13] = -nom_x[13] + true_x[13];
   out_6312984371750486880[14] = -nom_x[14] + true_x[14];
   out_6312984371750486880[15] = -nom_x[15] + true_x[15];
   out_6312984371750486880[16] = -nom_x[16] + true_x[16];
   out_6312984371750486880[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_224325017709947642) {
   out_224325017709947642[0] = 1.0;
   out_224325017709947642[1] = 0.0;
   out_224325017709947642[2] = 0.0;
   out_224325017709947642[3] = 0.0;
   out_224325017709947642[4] = 0.0;
   out_224325017709947642[5] = 0.0;
   out_224325017709947642[6] = 0.0;
   out_224325017709947642[7] = 0.0;
   out_224325017709947642[8] = 0.0;
   out_224325017709947642[9] = 0.0;
   out_224325017709947642[10] = 0.0;
   out_224325017709947642[11] = 0.0;
   out_224325017709947642[12] = 0.0;
   out_224325017709947642[13] = 0.0;
   out_224325017709947642[14] = 0.0;
   out_224325017709947642[15] = 0.0;
   out_224325017709947642[16] = 0.0;
   out_224325017709947642[17] = 0.0;
   out_224325017709947642[18] = 0.0;
   out_224325017709947642[19] = 1.0;
   out_224325017709947642[20] = 0.0;
   out_224325017709947642[21] = 0.0;
   out_224325017709947642[22] = 0.0;
   out_224325017709947642[23] = 0.0;
   out_224325017709947642[24] = 0.0;
   out_224325017709947642[25] = 0.0;
   out_224325017709947642[26] = 0.0;
   out_224325017709947642[27] = 0.0;
   out_224325017709947642[28] = 0.0;
   out_224325017709947642[29] = 0.0;
   out_224325017709947642[30] = 0.0;
   out_224325017709947642[31] = 0.0;
   out_224325017709947642[32] = 0.0;
   out_224325017709947642[33] = 0.0;
   out_224325017709947642[34] = 0.0;
   out_224325017709947642[35] = 0.0;
   out_224325017709947642[36] = 0.0;
   out_224325017709947642[37] = 0.0;
   out_224325017709947642[38] = 1.0;
   out_224325017709947642[39] = 0.0;
   out_224325017709947642[40] = 0.0;
   out_224325017709947642[41] = 0.0;
   out_224325017709947642[42] = 0.0;
   out_224325017709947642[43] = 0.0;
   out_224325017709947642[44] = 0.0;
   out_224325017709947642[45] = 0.0;
   out_224325017709947642[46] = 0.0;
   out_224325017709947642[47] = 0.0;
   out_224325017709947642[48] = 0.0;
   out_224325017709947642[49] = 0.0;
   out_224325017709947642[50] = 0.0;
   out_224325017709947642[51] = 0.0;
   out_224325017709947642[52] = 0.0;
   out_224325017709947642[53] = 0.0;
   out_224325017709947642[54] = 0.0;
   out_224325017709947642[55] = 0.0;
   out_224325017709947642[56] = 0.0;
   out_224325017709947642[57] = 1.0;
   out_224325017709947642[58] = 0.0;
   out_224325017709947642[59] = 0.0;
   out_224325017709947642[60] = 0.0;
   out_224325017709947642[61] = 0.0;
   out_224325017709947642[62] = 0.0;
   out_224325017709947642[63] = 0.0;
   out_224325017709947642[64] = 0.0;
   out_224325017709947642[65] = 0.0;
   out_224325017709947642[66] = 0.0;
   out_224325017709947642[67] = 0.0;
   out_224325017709947642[68] = 0.0;
   out_224325017709947642[69] = 0.0;
   out_224325017709947642[70] = 0.0;
   out_224325017709947642[71] = 0.0;
   out_224325017709947642[72] = 0.0;
   out_224325017709947642[73] = 0.0;
   out_224325017709947642[74] = 0.0;
   out_224325017709947642[75] = 0.0;
   out_224325017709947642[76] = 1.0;
   out_224325017709947642[77] = 0.0;
   out_224325017709947642[78] = 0.0;
   out_224325017709947642[79] = 0.0;
   out_224325017709947642[80] = 0.0;
   out_224325017709947642[81] = 0.0;
   out_224325017709947642[82] = 0.0;
   out_224325017709947642[83] = 0.0;
   out_224325017709947642[84] = 0.0;
   out_224325017709947642[85] = 0.0;
   out_224325017709947642[86] = 0.0;
   out_224325017709947642[87] = 0.0;
   out_224325017709947642[88] = 0.0;
   out_224325017709947642[89] = 0.0;
   out_224325017709947642[90] = 0.0;
   out_224325017709947642[91] = 0.0;
   out_224325017709947642[92] = 0.0;
   out_224325017709947642[93] = 0.0;
   out_224325017709947642[94] = 0.0;
   out_224325017709947642[95] = 1.0;
   out_224325017709947642[96] = 0.0;
   out_224325017709947642[97] = 0.0;
   out_224325017709947642[98] = 0.0;
   out_224325017709947642[99] = 0.0;
   out_224325017709947642[100] = 0.0;
   out_224325017709947642[101] = 0.0;
   out_224325017709947642[102] = 0.0;
   out_224325017709947642[103] = 0.0;
   out_224325017709947642[104] = 0.0;
   out_224325017709947642[105] = 0.0;
   out_224325017709947642[106] = 0.0;
   out_224325017709947642[107] = 0.0;
   out_224325017709947642[108] = 0.0;
   out_224325017709947642[109] = 0.0;
   out_224325017709947642[110] = 0.0;
   out_224325017709947642[111] = 0.0;
   out_224325017709947642[112] = 0.0;
   out_224325017709947642[113] = 0.0;
   out_224325017709947642[114] = 1.0;
   out_224325017709947642[115] = 0.0;
   out_224325017709947642[116] = 0.0;
   out_224325017709947642[117] = 0.0;
   out_224325017709947642[118] = 0.0;
   out_224325017709947642[119] = 0.0;
   out_224325017709947642[120] = 0.0;
   out_224325017709947642[121] = 0.0;
   out_224325017709947642[122] = 0.0;
   out_224325017709947642[123] = 0.0;
   out_224325017709947642[124] = 0.0;
   out_224325017709947642[125] = 0.0;
   out_224325017709947642[126] = 0.0;
   out_224325017709947642[127] = 0.0;
   out_224325017709947642[128] = 0.0;
   out_224325017709947642[129] = 0.0;
   out_224325017709947642[130] = 0.0;
   out_224325017709947642[131] = 0.0;
   out_224325017709947642[132] = 0.0;
   out_224325017709947642[133] = 1.0;
   out_224325017709947642[134] = 0.0;
   out_224325017709947642[135] = 0.0;
   out_224325017709947642[136] = 0.0;
   out_224325017709947642[137] = 0.0;
   out_224325017709947642[138] = 0.0;
   out_224325017709947642[139] = 0.0;
   out_224325017709947642[140] = 0.0;
   out_224325017709947642[141] = 0.0;
   out_224325017709947642[142] = 0.0;
   out_224325017709947642[143] = 0.0;
   out_224325017709947642[144] = 0.0;
   out_224325017709947642[145] = 0.0;
   out_224325017709947642[146] = 0.0;
   out_224325017709947642[147] = 0.0;
   out_224325017709947642[148] = 0.0;
   out_224325017709947642[149] = 0.0;
   out_224325017709947642[150] = 0.0;
   out_224325017709947642[151] = 0.0;
   out_224325017709947642[152] = 1.0;
   out_224325017709947642[153] = 0.0;
   out_224325017709947642[154] = 0.0;
   out_224325017709947642[155] = 0.0;
   out_224325017709947642[156] = 0.0;
   out_224325017709947642[157] = 0.0;
   out_224325017709947642[158] = 0.0;
   out_224325017709947642[159] = 0.0;
   out_224325017709947642[160] = 0.0;
   out_224325017709947642[161] = 0.0;
   out_224325017709947642[162] = 0.0;
   out_224325017709947642[163] = 0.0;
   out_224325017709947642[164] = 0.0;
   out_224325017709947642[165] = 0.0;
   out_224325017709947642[166] = 0.0;
   out_224325017709947642[167] = 0.0;
   out_224325017709947642[168] = 0.0;
   out_224325017709947642[169] = 0.0;
   out_224325017709947642[170] = 0.0;
   out_224325017709947642[171] = 1.0;
   out_224325017709947642[172] = 0.0;
   out_224325017709947642[173] = 0.0;
   out_224325017709947642[174] = 0.0;
   out_224325017709947642[175] = 0.0;
   out_224325017709947642[176] = 0.0;
   out_224325017709947642[177] = 0.0;
   out_224325017709947642[178] = 0.0;
   out_224325017709947642[179] = 0.0;
   out_224325017709947642[180] = 0.0;
   out_224325017709947642[181] = 0.0;
   out_224325017709947642[182] = 0.0;
   out_224325017709947642[183] = 0.0;
   out_224325017709947642[184] = 0.0;
   out_224325017709947642[185] = 0.0;
   out_224325017709947642[186] = 0.0;
   out_224325017709947642[187] = 0.0;
   out_224325017709947642[188] = 0.0;
   out_224325017709947642[189] = 0.0;
   out_224325017709947642[190] = 1.0;
   out_224325017709947642[191] = 0.0;
   out_224325017709947642[192] = 0.0;
   out_224325017709947642[193] = 0.0;
   out_224325017709947642[194] = 0.0;
   out_224325017709947642[195] = 0.0;
   out_224325017709947642[196] = 0.0;
   out_224325017709947642[197] = 0.0;
   out_224325017709947642[198] = 0.0;
   out_224325017709947642[199] = 0.0;
   out_224325017709947642[200] = 0.0;
   out_224325017709947642[201] = 0.0;
   out_224325017709947642[202] = 0.0;
   out_224325017709947642[203] = 0.0;
   out_224325017709947642[204] = 0.0;
   out_224325017709947642[205] = 0.0;
   out_224325017709947642[206] = 0.0;
   out_224325017709947642[207] = 0.0;
   out_224325017709947642[208] = 0.0;
   out_224325017709947642[209] = 1.0;
   out_224325017709947642[210] = 0.0;
   out_224325017709947642[211] = 0.0;
   out_224325017709947642[212] = 0.0;
   out_224325017709947642[213] = 0.0;
   out_224325017709947642[214] = 0.0;
   out_224325017709947642[215] = 0.0;
   out_224325017709947642[216] = 0.0;
   out_224325017709947642[217] = 0.0;
   out_224325017709947642[218] = 0.0;
   out_224325017709947642[219] = 0.0;
   out_224325017709947642[220] = 0.0;
   out_224325017709947642[221] = 0.0;
   out_224325017709947642[222] = 0.0;
   out_224325017709947642[223] = 0.0;
   out_224325017709947642[224] = 0.0;
   out_224325017709947642[225] = 0.0;
   out_224325017709947642[226] = 0.0;
   out_224325017709947642[227] = 0.0;
   out_224325017709947642[228] = 1.0;
   out_224325017709947642[229] = 0.0;
   out_224325017709947642[230] = 0.0;
   out_224325017709947642[231] = 0.0;
   out_224325017709947642[232] = 0.0;
   out_224325017709947642[233] = 0.0;
   out_224325017709947642[234] = 0.0;
   out_224325017709947642[235] = 0.0;
   out_224325017709947642[236] = 0.0;
   out_224325017709947642[237] = 0.0;
   out_224325017709947642[238] = 0.0;
   out_224325017709947642[239] = 0.0;
   out_224325017709947642[240] = 0.0;
   out_224325017709947642[241] = 0.0;
   out_224325017709947642[242] = 0.0;
   out_224325017709947642[243] = 0.0;
   out_224325017709947642[244] = 0.0;
   out_224325017709947642[245] = 0.0;
   out_224325017709947642[246] = 0.0;
   out_224325017709947642[247] = 1.0;
   out_224325017709947642[248] = 0.0;
   out_224325017709947642[249] = 0.0;
   out_224325017709947642[250] = 0.0;
   out_224325017709947642[251] = 0.0;
   out_224325017709947642[252] = 0.0;
   out_224325017709947642[253] = 0.0;
   out_224325017709947642[254] = 0.0;
   out_224325017709947642[255] = 0.0;
   out_224325017709947642[256] = 0.0;
   out_224325017709947642[257] = 0.0;
   out_224325017709947642[258] = 0.0;
   out_224325017709947642[259] = 0.0;
   out_224325017709947642[260] = 0.0;
   out_224325017709947642[261] = 0.0;
   out_224325017709947642[262] = 0.0;
   out_224325017709947642[263] = 0.0;
   out_224325017709947642[264] = 0.0;
   out_224325017709947642[265] = 0.0;
   out_224325017709947642[266] = 1.0;
   out_224325017709947642[267] = 0.0;
   out_224325017709947642[268] = 0.0;
   out_224325017709947642[269] = 0.0;
   out_224325017709947642[270] = 0.0;
   out_224325017709947642[271] = 0.0;
   out_224325017709947642[272] = 0.0;
   out_224325017709947642[273] = 0.0;
   out_224325017709947642[274] = 0.0;
   out_224325017709947642[275] = 0.0;
   out_224325017709947642[276] = 0.0;
   out_224325017709947642[277] = 0.0;
   out_224325017709947642[278] = 0.0;
   out_224325017709947642[279] = 0.0;
   out_224325017709947642[280] = 0.0;
   out_224325017709947642[281] = 0.0;
   out_224325017709947642[282] = 0.0;
   out_224325017709947642[283] = 0.0;
   out_224325017709947642[284] = 0.0;
   out_224325017709947642[285] = 1.0;
   out_224325017709947642[286] = 0.0;
   out_224325017709947642[287] = 0.0;
   out_224325017709947642[288] = 0.0;
   out_224325017709947642[289] = 0.0;
   out_224325017709947642[290] = 0.0;
   out_224325017709947642[291] = 0.0;
   out_224325017709947642[292] = 0.0;
   out_224325017709947642[293] = 0.0;
   out_224325017709947642[294] = 0.0;
   out_224325017709947642[295] = 0.0;
   out_224325017709947642[296] = 0.0;
   out_224325017709947642[297] = 0.0;
   out_224325017709947642[298] = 0.0;
   out_224325017709947642[299] = 0.0;
   out_224325017709947642[300] = 0.0;
   out_224325017709947642[301] = 0.0;
   out_224325017709947642[302] = 0.0;
   out_224325017709947642[303] = 0.0;
   out_224325017709947642[304] = 1.0;
   out_224325017709947642[305] = 0.0;
   out_224325017709947642[306] = 0.0;
   out_224325017709947642[307] = 0.0;
   out_224325017709947642[308] = 0.0;
   out_224325017709947642[309] = 0.0;
   out_224325017709947642[310] = 0.0;
   out_224325017709947642[311] = 0.0;
   out_224325017709947642[312] = 0.0;
   out_224325017709947642[313] = 0.0;
   out_224325017709947642[314] = 0.0;
   out_224325017709947642[315] = 0.0;
   out_224325017709947642[316] = 0.0;
   out_224325017709947642[317] = 0.0;
   out_224325017709947642[318] = 0.0;
   out_224325017709947642[319] = 0.0;
   out_224325017709947642[320] = 0.0;
   out_224325017709947642[321] = 0.0;
   out_224325017709947642[322] = 0.0;
   out_224325017709947642[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_4868966658064403574) {
   out_4868966658064403574[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_4868966658064403574[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_4868966658064403574[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_4868966658064403574[3] = dt*state[12] + state[3];
   out_4868966658064403574[4] = dt*state[13] + state[4];
   out_4868966658064403574[5] = dt*state[14] + state[5];
   out_4868966658064403574[6] = state[6];
   out_4868966658064403574[7] = state[7];
   out_4868966658064403574[8] = state[8];
   out_4868966658064403574[9] = state[9];
   out_4868966658064403574[10] = state[10];
   out_4868966658064403574[11] = state[11];
   out_4868966658064403574[12] = state[12];
   out_4868966658064403574[13] = state[13];
   out_4868966658064403574[14] = state[14];
   out_4868966658064403574[15] = state[15];
   out_4868966658064403574[16] = state[16];
   out_4868966658064403574[17] = state[17];
}
void F_fun(double *state, double dt, double *out_6608486148368464816) {
   out_6608486148368464816[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6608486148368464816[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6608486148368464816[2] = 0;
   out_6608486148368464816[3] = 0;
   out_6608486148368464816[4] = 0;
   out_6608486148368464816[5] = 0;
   out_6608486148368464816[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6608486148368464816[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6608486148368464816[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_6608486148368464816[9] = 0;
   out_6608486148368464816[10] = 0;
   out_6608486148368464816[11] = 0;
   out_6608486148368464816[12] = 0;
   out_6608486148368464816[13] = 0;
   out_6608486148368464816[14] = 0;
   out_6608486148368464816[15] = 0;
   out_6608486148368464816[16] = 0;
   out_6608486148368464816[17] = 0;
   out_6608486148368464816[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6608486148368464816[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6608486148368464816[20] = 0;
   out_6608486148368464816[21] = 0;
   out_6608486148368464816[22] = 0;
   out_6608486148368464816[23] = 0;
   out_6608486148368464816[24] = 0;
   out_6608486148368464816[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6608486148368464816[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_6608486148368464816[27] = 0;
   out_6608486148368464816[28] = 0;
   out_6608486148368464816[29] = 0;
   out_6608486148368464816[30] = 0;
   out_6608486148368464816[31] = 0;
   out_6608486148368464816[32] = 0;
   out_6608486148368464816[33] = 0;
   out_6608486148368464816[34] = 0;
   out_6608486148368464816[35] = 0;
   out_6608486148368464816[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6608486148368464816[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6608486148368464816[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6608486148368464816[39] = 0;
   out_6608486148368464816[40] = 0;
   out_6608486148368464816[41] = 0;
   out_6608486148368464816[42] = 0;
   out_6608486148368464816[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6608486148368464816[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_6608486148368464816[45] = 0;
   out_6608486148368464816[46] = 0;
   out_6608486148368464816[47] = 0;
   out_6608486148368464816[48] = 0;
   out_6608486148368464816[49] = 0;
   out_6608486148368464816[50] = 0;
   out_6608486148368464816[51] = 0;
   out_6608486148368464816[52] = 0;
   out_6608486148368464816[53] = 0;
   out_6608486148368464816[54] = 0;
   out_6608486148368464816[55] = 0;
   out_6608486148368464816[56] = 0;
   out_6608486148368464816[57] = 1;
   out_6608486148368464816[58] = 0;
   out_6608486148368464816[59] = 0;
   out_6608486148368464816[60] = 0;
   out_6608486148368464816[61] = 0;
   out_6608486148368464816[62] = 0;
   out_6608486148368464816[63] = 0;
   out_6608486148368464816[64] = 0;
   out_6608486148368464816[65] = 0;
   out_6608486148368464816[66] = dt;
   out_6608486148368464816[67] = 0;
   out_6608486148368464816[68] = 0;
   out_6608486148368464816[69] = 0;
   out_6608486148368464816[70] = 0;
   out_6608486148368464816[71] = 0;
   out_6608486148368464816[72] = 0;
   out_6608486148368464816[73] = 0;
   out_6608486148368464816[74] = 0;
   out_6608486148368464816[75] = 0;
   out_6608486148368464816[76] = 1;
   out_6608486148368464816[77] = 0;
   out_6608486148368464816[78] = 0;
   out_6608486148368464816[79] = 0;
   out_6608486148368464816[80] = 0;
   out_6608486148368464816[81] = 0;
   out_6608486148368464816[82] = 0;
   out_6608486148368464816[83] = 0;
   out_6608486148368464816[84] = 0;
   out_6608486148368464816[85] = dt;
   out_6608486148368464816[86] = 0;
   out_6608486148368464816[87] = 0;
   out_6608486148368464816[88] = 0;
   out_6608486148368464816[89] = 0;
   out_6608486148368464816[90] = 0;
   out_6608486148368464816[91] = 0;
   out_6608486148368464816[92] = 0;
   out_6608486148368464816[93] = 0;
   out_6608486148368464816[94] = 0;
   out_6608486148368464816[95] = 1;
   out_6608486148368464816[96] = 0;
   out_6608486148368464816[97] = 0;
   out_6608486148368464816[98] = 0;
   out_6608486148368464816[99] = 0;
   out_6608486148368464816[100] = 0;
   out_6608486148368464816[101] = 0;
   out_6608486148368464816[102] = 0;
   out_6608486148368464816[103] = 0;
   out_6608486148368464816[104] = dt;
   out_6608486148368464816[105] = 0;
   out_6608486148368464816[106] = 0;
   out_6608486148368464816[107] = 0;
   out_6608486148368464816[108] = 0;
   out_6608486148368464816[109] = 0;
   out_6608486148368464816[110] = 0;
   out_6608486148368464816[111] = 0;
   out_6608486148368464816[112] = 0;
   out_6608486148368464816[113] = 0;
   out_6608486148368464816[114] = 1;
   out_6608486148368464816[115] = 0;
   out_6608486148368464816[116] = 0;
   out_6608486148368464816[117] = 0;
   out_6608486148368464816[118] = 0;
   out_6608486148368464816[119] = 0;
   out_6608486148368464816[120] = 0;
   out_6608486148368464816[121] = 0;
   out_6608486148368464816[122] = 0;
   out_6608486148368464816[123] = 0;
   out_6608486148368464816[124] = 0;
   out_6608486148368464816[125] = 0;
   out_6608486148368464816[126] = 0;
   out_6608486148368464816[127] = 0;
   out_6608486148368464816[128] = 0;
   out_6608486148368464816[129] = 0;
   out_6608486148368464816[130] = 0;
   out_6608486148368464816[131] = 0;
   out_6608486148368464816[132] = 0;
   out_6608486148368464816[133] = 1;
   out_6608486148368464816[134] = 0;
   out_6608486148368464816[135] = 0;
   out_6608486148368464816[136] = 0;
   out_6608486148368464816[137] = 0;
   out_6608486148368464816[138] = 0;
   out_6608486148368464816[139] = 0;
   out_6608486148368464816[140] = 0;
   out_6608486148368464816[141] = 0;
   out_6608486148368464816[142] = 0;
   out_6608486148368464816[143] = 0;
   out_6608486148368464816[144] = 0;
   out_6608486148368464816[145] = 0;
   out_6608486148368464816[146] = 0;
   out_6608486148368464816[147] = 0;
   out_6608486148368464816[148] = 0;
   out_6608486148368464816[149] = 0;
   out_6608486148368464816[150] = 0;
   out_6608486148368464816[151] = 0;
   out_6608486148368464816[152] = 1;
   out_6608486148368464816[153] = 0;
   out_6608486148368464816[154] = 0;
   out_6608486148368464816[155] = 0;
   out_6608486148368464816[156] = 0;
   out_6608486148368464816[157] = 0;
   out_6608486148368464816[158] = 0;
   out_6608486148368464816[159] = 0;
   out_6608486148368464816[160] = 0;
   out_6608486148368464816[161] = 0;
   out_6608486148368464816[162] = 0;
   out_6608486148368464816[163] = 0;
   out_6608486148368464816[164] = 0;
   out_6608486148368464816[165] = 0;
   out_6608486148368464816[166] = 0;
   out_6608486148368464816[167] = 0;
   out_6608486148368464816[168] = 0;
   out_6608486148368464816[169] = 0;
   out_6608486148368464816[170] = 0;
   out_6608486148368464816[171] = 1;
   out_6608486148368464816[172] = 0;
   out_6608486148368464816[173] = 0;
   out_6608486148368464816[174] = 0;
   out_6608486148368464816[175] = 0;
   out_6608486148368464816[176] = 0;
   out_6608486148368464816[177] = 0;
   out_6608486148368464816[178] = 0;
   out_6608486148368464816[179] = 0;
   out_6608486148368464816[180] = 0;
   out_6608486148368464816[181] = 0;
   out_6608486148368464816[182] = 0;
   out_6608486148368464816[183] = 0;
   out_6608486148368464816[184] = 0;
   out_6608486148368464816[185] = 0;
   out_6608486148368464816[186] = 0;
   out_6608486148368464816[187] = 0;
   out_6608486148368464816[188] = 0;
   out_6608486148368464816[189] = 0;
   out_6608486148368464816[190] = 1;
   out_6608486148368464816[191] = 0;
   out_6608486148368464816[192] = 0;
   out_6608486148368464816[193] = 0;
   out_6608486148368464816[194] = 0;
   out_6608486148368464816[195] = 0;
   out_6608486148368464816[196] = 0;
   out_6608486148368464816[197] = 0;
   out_6608486148368464816[198] = 0;
   out_6608486148368464816[199] = 0;
   out_6608486148368464816[200] = 0;
   out_6608486148368464816[201] = 0;
   out_6608486148368464816[202] = 0;
   out_6608486148368464816[203] = 0;
   out_6608486148368464816[204] = 0;
   out_6608486148368464816[205] = 0;
   out_6608486148368464816[206] = 0;
   out_6608486148368464816[207] = 0;
   out_6608486148368464816[208] = 0;
   out_6608486148368464816[209] = 1;
   out_6608486148368464816[210] = 0;
   out_6608486148368464816[211] = 0;
   out_6608486148368464816[212] = 0;
   out_6608486148368464816[213] = 0;
   out_6608486148368464816[214] = 0;
   out_6608486148368464816[215] = 0;
   out_6608486148368464816[216] = 0;
   out_6608486148368464816[217] = 0;
   out_6608486148368464816[218] = 0;
   out_6608486148368464816[219] = 0;
   out_6608486148368464816[220] = 0;
   out_6608486148368464816[221] = 0;
   out_6608486148368464816[222] = 0;
   out_6608486148368464816[223] = 0;
   out_6608486148368464816[224] = 0;
   out_6608486148368464816[225] = 0;
   out_6608486148368464816[226] = 0;
   out_6608486148368464816[227] = 0;
   out_6608486148368464816[228] = 1;
   out_6608486148368464816[229] = 0;
   out_6608486148368464816[230] = 0;
   out_6608486148368464816[231] = 0;
   out_6608486148368464816[232] = 0;
   out_6608486148368464816[233] = 0;
   out_6608486148368464816[234] = 0;
   out_6608486148368464816[235] = 0;
   out_6608486148368464816[236] = 0;
   out_6608486148368464816[237] = 0;
   out_6608486148368464816[238] = 0;
   out_6608486148368464816[239] = 0;
   out_6608486148368464816[240] = 0;
   out_6608486148368464816[241] = 0;
   out_6608486148368464816[242] = 0;
   out_6608486148368464816[243] = 0;
   out_6608486148368464816[244] = 0;
   out_6608486148368464816[245] = 0;
   out_6608486148368464816[246] = 0;
   out_6608486148368464816[247] = 1;
   out_6608486148368464816[248] = 0;
   out_6608486148368464816[249] = 0;
   out_6608486148368464816[250] = 0;
   out_6608486148368464816[251] = 0;
   out_6608486148368464816[252] = 0;
   out_6608486148368464816[253] = 0;
   out_6608486148368464816[254] = 0;
   out_6608486148368464816[255] = 0;
   out_6608486148368464816[256] = 0;
   out_6608486148368464816[257] = 0;
   out_6608486148368464816[258] = 0;
   out_6608486148368464816[259] = 0;
   out_6608486148368464816[260] = 0;
   out_6608486148368464816[261] = 0;
   out_6608486148368464816[262] = 0;
   out_6608486148368464816[263] = 0;
   out_6608486148368464816[264] = 0;
   out_6608486148368464816[265] = 0;
   out_6608486148368464816[266] = 1;
   out_6608486148368464816[267] = 0;
   out_6608486148368464816[268] = 0;
   out_6608486148368464816[269] = 0;
   out_6608486148368464816[270] = 0;
   out_6608486148368464816[271] = 0;
   out_6608486148368464816[272] = 0;
   out_6608486148368464816[273] = 0;
   out_6608486148368464816[274] = 0;
   out_6608486148368464816[275] = 0;
   out_6608486148368464816[276] = 0;
   out_6608486148368464816[277] = 0;
   out_6608486148368464816[278] = 0;
   out_6608486148368464816[279] = 0;
   out_6608486148368464816[280] = 0;
   out_6608486148368464816[281] = 0;
   out_6608486148368464816[282] = 0;
   out_6608486148368464816[283] = 0;
   out_6608486148368464816[284] = 0;
   out_6608486148368464816[285] = 1;
   out_6608486148368464816[286] = 0;
   out_6608486148368464816[287] = 0;
   out_6608486148368464816[288] = 0;
   out_6608486148368464816[289] = 0;
   out_6608486148368464816[290] = 0;
   out_6608486148368464816[291] = 0;
   out_6608486148368464816[292] = 0;
   out_6608486148368464816[293] = 0;
   out_6608486148368464816[294] = 0;
   out_6608486148368464816[295] = 0;
   out_6608486148368464816[296] = 0;
   out_6608486148368464816[297] = 0;
   out_6608486148368464816[298] = 0;
   out_6608486148368464816[299] = 0;
   out_6608486148368464816[300] = 0;
   out_6608486148368464816[301] = 0;
   out_6608486148368464816[302] = 0;
   out_6608486148368464816[303] = 0;
   out_6608486148368464816[304] = 1;
   out_6608486148368464816[305] = 0;
   out_6608486148368464816[306] = 0;
   out_6608486148368464816[307] = 0;
   out_6608486148368464816[308] = 0;
   out_6608486148368464816[309] = 0;
   out_6608486148368464816[310] = 0;
   out_6608486148368464816[311] = 0;
   out_6608486148368464816[312] = 0;
   out_6608486148368464816[313] = 0;
   out_6608486148368464816[314] = 0;
   out_6608486148368464816[315] = 0;
   out_6608486148368464816[316] = 0;
   out_6608486148368464816[317] = 0;
   out_6608486148368464816[318] = 0;
   out_6608486148368464816[319] = 0;
   out_6608486148368464816[320] = 0;
   out_6608486148368464816[321] = 0;
   out_6608486148368464816[322] = 0;
   out_6608486148368464816[323] = 1;
}
void h_4(double *state, double *unused, double *out_5850344940160978664) {
   out_5850344940160978664[0] = state[6] + state[9];
   out_5850344940160978664[1] = state[7] + state[10];
   out_5850344940160978664[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_4928193367329133093) {
   out_4928193367329133093[0] = 0;
   out_4928193367329133093[1] = 0;
   out_4928193367329133093[2] = 0;
   out_4928193367329133093[3] = 0;
   out_4928193367329133093[4] = 0;
   out_4928193367329133093[5] = 0;
   out_4928193367329133093[6] = 1;
   out_4928193367329133093[7] = 0;
   out_4928193367329133093[8] = 0;
   out_4928193367329133093[9] = 1;
   out_4928193367329133093[10] = 0;
   out_4928193367329133093[11] = 0;
   out_4928193367329133093[12] = 0;
   out_4928193367329133093[13] = 0;
   out_4928193367329133093[14] = 0;
   out_4928193367329133093[15] = 0;
   out_4928193367329133093[16] = 0;
   out_4928193367329133093[17] = 0;
   out_4928193367329133093[18] = 0;
   out_4928193367329133093[19] = 0;
   out_4928193367329133093[20] = 0;
   out_4928193367329133093[21] = 0;
   out_4928193367329133093[22] = 0;
   out_4928193367329133093[23] = 0;
   out_4928193367329133093[24] = 0;
   out_4928193367329133093[25] = 1;
   out_4928193367329133093[26] = 0;
   out_4928193367329133093[27] = 0;
   out_4928193367329133093[28] = 1;
   out_4928193367329133093[29] = 0;
   out_4928193367329133093[30] = 0;
   out_4928193367329133093[31] = 0;
   out_4928193367329133093[32] = 0;
   out_4928193367329133093[33] = 0;
   out_4928193367329133093[34] = 0;
   out_4928193367329133093[35] = 0;
   out_4928193367329133093[36] = 0;
   out_4928193367329133093[37] = 0;
   out_4928193367329133093[38] = 0;
   out_4928193367329133093[39] = 0;
   out_4928193367329133093[40] = 0;
   out_4928193367329133093[41] = 0;
   out_4928193367329133093[42] = 0;
   out_4928193367329133093[43] = 0;
   out_4928193367329133093[44] = 1;
   out_4928193367329133093[45] = 0;
   out_4928193367329133093[46] = 0;
   out_4928193367329133093[47] = 1;
   out_4928193367329133093[48] = 0;
   out_4928193367329133093[49] = 0;
   out_4928193367329133093[50] = 0;
   out_4928193367329133093[51] = 0;
   out_4928193367329133093[52] = 0;
   out_4928193367329133093[53] = 0;
}
void h_10(double *state, double *unused, double *out_5794598721507360610) {
   out_5794598721507360610[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_5794598721507360610[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_5794598721507360610[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_3433976201039055632) {
   out_3433976201039055632[0] = 0;
   out_3433976201039055632[1] = 9.8100000000000005*cos(state[1]);
   out_3433976201039055632[2] = 0;
   out_3433976201039055632[3] = 0;
   out_3433976201039055632[4] = -state[8];
   out_3433976201039055632[5] = state[7];
   out_3433976201039055632[6] = 0;
   out_3433976201039055632[7] = state[5];
   out_3433976201039055632[8] = -state[4];
   out_3433976201039055632[9] = 0;
   out_3433976201039055632[10] = 0;
   out_3433976201039055632[11] = 0;
   out_3433976201039055632[12] = 1;
   out_3433976201039055632[13] = 0;
   out_3433976201039055632[14] = 0;
   out_3433976201039055632[15] = 1;
   out_3433976201039055632[16] = 0;
   out_3433976201039055632[17] = 0;
   out_3433976201039055632[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_3433976201039055632[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_3433976201039055632[20] = 0;
   out_3433976201039055632[21] = state[8];
   out_3433976201039055632[22] = 0;
   out_3433976201039055632[23] = -state[6];
   out_3433976201039055632[24] = -state[5];
   out_3433976201039055632[25] = 0;
   out_3433976201039055632[26] = state[3];
   out_3433976201039055632[27] = 0;
   out_3433976201039055632[28] = 0;
   out_3433976201039055632[29] = 0;
   out_3433976201039055632[30] = 0;
   out_3433976201039055632[31] = 1;
   out_3433976201039055632[32] = 0;
   out_3433976201039055632[33] = 0;
   out_3433976201039055632[34] = 1;
   out_3433976201039055632[35] = 0;
   out_3433976201039055632[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_3433976201039055632[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_3433976201039055632[38] = 0;
   out_3433976201039055632[39] = -state[7];
   out_3433976201039055632[40] = state[6];
   out_3433976201039055632[41] = 0;
   out_3433976201039055632[42] = state[4];
   out_3433976201039055632[43] = -state[3];
   out_3433976201039055632[44] = 0;
   out_3433976201039055632[45] = 0;
   out_3433976201039055632[46] = 0;
   out_3433976201039055632[47] = 0;
   out_3433976201039055632[48] = 0;
   out_3433976201039055632[49] = 0;
   out_3433976201039055632[50] = 1;
   out_3433976201039055632[51] = 0;
   out_3433976201039055632[52] = 0;
   out_3433976201039055632[53] = 1;
}
void h_13(double *state, double *unused, double *out_8195803620907140265) {
   out_8195803620907140265[0] = state[3];
   out_8195803620907140265[1] = state[4];
   out_8195803620907140265[2] = state[5];
}
void H_13(double *state, double *unused, double *out_1094437904026609069) {
   out_1094437904026609069[0] = 0;
   out_1094437904026609069[1] = 0;
   out_1094437904026609069[2] = 0;
   out_1094437904026609069[3] = 1;
   out_1094437904026609069[4] = 0;
   out_1094437904026609069[5] = 0;
   out_1094437904026609069[6] = 0;
   out_1094437904026609069[7] = 0;
   out_1094437904026609069[8] = 0;
   out_1094437904026609069[9] = 0;
   out_1094437904026609069[10] = 0;
   out_1094437904026609069[11] = 0;
   out_1094437904026609069[12] = 0;
   out_1094437904026609069[13] = 0;
   out_1094437904026609069[14] = 0;
   out_1094437904026609069[15] = 0;
   out_1094437904026609069[16] = 0;
   out_1094437904026609069[17] = 0;
   out_1094437904026609069[18] = 0;
   out_1094437904026609069[19] = 0;
   out_1094437904026609069[20] = 0;
   out_1094437904026609069[21] = 0;
   out_1094437904026609069[22] = 1;
   out_1094437904026609069[23] = 0;
   out_1094437904026609069[24] = 0;
   out_1094437904026609069[25] = 0;
   out_1094437904026609069[26] = 0;
   out_1094437904026609069[27] = 0;
   out_1094437904026609069[28] = 0;
   out_1094437904026609069[29] = 0;
   out_1094437904026609069[30] = 0;
   out_1094437904026609069[31] = 0;
   out_1094437904026609069[32] = 0;
   out_1094437904026609069[33] = 0;
   out_1094437904026609069[34] = 0;
   out_1094437904026609069[35] = 0;
   out_1094437904026609069[36] = 0;
   out_1094437904026609069[37] = 0;
   out_1094437904026609069[38] = 0;
   out_1094437904026609069[39] = 0;
   out_1094437904026609069[40] = 0;
   out_1094437904026609069[41] = 1;
   out_1094437904026609069[42] = 0;
   out_1094437904026609069[43] = 0;
   out_1094437904026609069[44] = 0;
   out_1094437904026609069[45] = 0;
   out_1094437904026609069[46] = 0;
   out_1094437904026609069[47] = 0;
   out_1094437904026609069[48] = 0;
   out_1094437904026609069[49] = 0;
   out_1094437904026609069[50] = 0;
   out_1094437904026609069[51] = 0;
   out_1094437904026609069[52] = 0;
   out_1094437904026609069[53] = 0;
}
void h_14(double *state, double *unused, double *out_6470696105574936772) {
   out_6470696105574936772[0] = state[6];
   out_6470696105574936772[1] = state[7];
   out_6470696105574936772[2] = state[8];
}
void H_14(double *state, double *unused, double *out_1845404935033760797) {
   out_1845404935033760797[0] = 0;
   out_1845404935033760797[1] = 0;
   out_1845404935033760797[2] = 0;
   out_1845404935033760797[3] = 0;
   out_1845404935033760797[4] = 0;
   out_1845404935033760797[5] = 0;
   out_1845404935033760797[6] = 1;
   out_1845404935033760797[7] = 0;
   out_1845404935033760797[8] = 0;
   out_1845404935033760797[9] = 0;
   out_1845404935033760797[10] = 0;
   out_1845404935033760797[11] = 0;
   out_1845404935033760797[12] = 0;
   out_1845404935033760797[13] = 0;
   out_1845404935033760797[14] = 0;
   out_1845404935033760797[15] = 0;
   out_1845404935033760797[16] = 0;
   out_1845404935033760797[17] = 0;
   out_1845404935033760797[18] = 0;
   out_1845404935033760797[19] = 0;
   out_1845404935033760797[20] = 0;
   out_1845404935033760797[21] = 0;
   out_1845404935033760797[22] = 0;
   out_1845404935033760797[23] = 0;
   out_1845404935033760797[24] = 0;
   out_1845404935033760797[25] = 1;
   out_1845404935033760797[26] = 0;
   out_1845404935033760797[27] = 0;
   out_1845404935033760797[28] = 0;
   out_1845404935033760797[29] = 0;
   out_1845404935033760797[30] = 0;
   out_1845404935033760797[31] = 0;
   out_1845404935033760797[32] = 0;
   out_1845404935033760797[33] = 0;
   out_1845404935033760797[34] = 0;
   out_1845404935033760797[35] = 0;
   out_1845404935033760797[36] = 0;
   out_1845404935033760797[37] = 0;
   out_1845404935033760797[38] = 0;
   out_1845404935033760797[39] = 0;
   out_1845404935033760797[40] = 0;
   out_1845404935033760797[41] = 0;
   out_1845404935033760797[42] = 0;
   out_1845404935033760797[43] = 0;
   out_1845404935033760797[44] = 1;
   out_1845404935033760797[45] = 0;
   out_1845404935033760797[46] = 0;
   out_1845404935033760797[47] = 0;
   out_1845404935033760797[48] = 0;
   out_1845404935033760797[49] = 0;
   out_1845404935033760797[50] = 0;
   out_1845404935033760797[51] = 0;
   out_1845404935033760797[52] = 0;
   out_1845404935033760797[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_7358966372461207973) {
  err_fun(nom_x, delta_x, out_7358966372461207973);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_6312984371750486880) {
  inv_err_fun(nom_x, true_x, out_6312984371750486880);
}
void pose_H_mod_fun(double *state, double *out_224325017709947642) {
  H_mod_fun(state, out_224325017709947642);
}
void pose_f_fun(double *state, double dt, double *out_4868966658064403574) {
  f_fun(state,  dt, out_4868966658064403574);
}
void pose_F_fun(double *state, double dt, double *out_6608486148368464816) {
  F_fun(state,  dt, out_6608486148368464816);
}
void pose_h_4(double *state, double *unused, double *out_5850344940160978664) {
  h_4(state, unused, out_5850344940160978664);
}
void pose_H_4(double *state, double *unused, double *out_4928193367329133093) {
  H_4(state, unused, out_4928193367329133093);
}
void pose_h_10(double *state, double *unused, double *out_5794598721507360610) {
  h_10(state, unused, out_5794598721507360610);
}
void pose_H_10(double *state, double *unused, double *out_3433976201039055632) {
  H_10(state, unused, out_3433976201039055632);
}
void pose_h_13(double *state, double *unused, double *out_8195803620907140265) {
  h_13(state, unused, out_8195803620907140265);
}
void pose_H_13(double *state, double *unused, double *out_1094437904026609069) {
  H_13(state, unused, out_1094437904026609069);
}
void pose_h_14(double *state, double *unused, double *out_6470696105574936772) {
  h_14(state, unused, out_6470696105574936772);
}
void pose_H_14(double *state, double *unused, double *out_1845404935033760797) {
  H_14(state, unused, out_1845404935033760797);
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
