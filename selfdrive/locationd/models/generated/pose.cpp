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
void err_fun(double *nom_x, double *delta_x, double *out_7103916075550457098) {
   out_7103916075550457098[0] = delta_x[0] + nom_x[0];
   out_7103916075550457098[1] = delta_x[1] + nom_x[1];
   out_7103916075550457098[2] = delta_x[2] + nom_x[2];
   out_7103916075550457098[3] = delta_x[3] + nom_x[3];
   out_7103916075550457098[4] = delta_x[4] + nom_x[4];
   out_7103916075550457098[5] = delta_x[5] + nom_x[5];
   out_7103916075550457098[6] = delta_x[6] + nom_x[6];
   out_7103916075550457098[7] = delta_x[7] + nom_x[7];
   out_7103916075550457098[8] = delta_x[8] + nom_x[8];
   out_7103916075550457098[9] = delta_x[9] + nom_x[9];
   out_7103916075550457098[10] = delta_x[10] + nom_x[10];
   out_7103916075550457098[11] = delta_x[11] + nom_x[11];
   out_7103916075550457098[12] = delta_x[12] + nom_x[12];
   out_7103916075550457098[13] = delta_x[13] + nom_x[13];
   out_7103916075550457098[14] = delta_x[14] + nom_x[14];
   out_7103916075550457098[15] = delta_x[15] + nom_x[15];
   out_7103916075550457098[16] = delta_x[16] + nom_x[16];
   out_7103916075550457098[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_5148278931307814556) {
   out_5148278931307814556[0] = -nom_x[0] + true_x[0];
   out_5148278931307814556[1] = -nom_x[1] + true_x[1];
   out_5148278931307814556[2] = -nom_x[2] + true_x[2];
   out_5148278931307814556[3] = -nom_x[3] + true_x[3];
   out_5148278931307814556[4] = -nom_x[4] + true_x[4];
   out_5148278931307814556[5] = -nom_x[5] + true_x[5];
   out_5148278931307814556[6] = -nom_x[6] + true_x[6];
   out_5148278931307814556[7] = -nom_x[7] + true_x[7];
   out_5148278931307814556[8] = -nom_x[8] + true_x[8];
   out_5148278931307814556[9] = -nom_x[9] + true_x[9];
   out_5148278931307814556[10] = -nom_x[10] + true_x[10];
   out_5148278931307814556[11] = -nom_x[11] + true_x[11];
   out_5148278931307814556[12] = -nom_x[12] + true_x[12];
   out_5148278931307814556[13] = -nom_x[13] + true_x[13];
   out_5148278931307814556[14] = -nom_x[14] + true_x[14];
   out_5148278931307814556[15] = -nom_x[15] + true_x[15];
   out_5148278931307814556[16] = -nom_x[16] + true_x[16];
   out_5148278931307814556[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_4910558207785596021) {
   out_4910558207785596021[0] = 1.0;
   out_4910558207785596021[1] = 0.0;
   out_4910558207785596021[2] = 0.0;
   out_4910558207785596021[3] = 0.0;
   out_4910558207785596021[4] = 0.0;
   out_4910558207785596021[5] = 0.0;
   out_4910558207785596021[6] = 0.0;
   out_4910558207785596021[7] = 0.0;
   out_4910558207785596021[8] = 0.0;
   out_4910558207785596021[9] = 0.0;
   out_4910558207785596021[10] = 0.0;
   out_4910558207785596021[11] = 0.0;
   out_4910558207785596021[12] = 0.0;
   out_4910558207785596021[13] = 0.0;
   out_4910558207785596021[14] = 0.0;
   out_4910558207785596021[15] = 0.0;
   out_4910558207785596021[16] = 0.0;
   out_4910558207785596021[17] = 0.0;
   out_4910558207785596021[18] = 0.0;
   out_4910558207785596021[19] = 1.0;
   out_4910558207785596021[20] = 0.0;
   out_4910558207785596021[21] = 0.0;
   out_4910558207785596021[22] = 0.0;
   out_4910558207785596021[23] = 0.0;
   out_4910558207785596021[24] = 0.0;
   out_4910558207785596021[25] = 0.0;
   out_4910558207785596021[26] = 0.0;
   out_4910558207785596021[27] = 0.0;
   out_4910558207785596021[28] = 0.0;
   out_4910558207785596021[29] = 0.0;
   out_4910558207785596021[30] = 0.0;
   out_4910558207785596021[31] = 0.0;
   out_4910558207785596021[32] = 0.0;
   out_4910558207785596021[33] = 0.0;
   out_4910558207785596021[34] = 0.0;
   out_4910558207785596021[35] = 0.0;
   out_4910558207785596021[36] = 0.0;
   out_4910558207785596021[37] = 0.0;
   out_4910558207785596021[38] = 1.0;
   out_4910558207785596021[39] = 0.0;
   out_4910558207785596021[40] = 0.0;
   out_4910558207785596021[41] = 0.0;
   out_4910558207785596021[42] = 0.0;
   out_4910558207785596021[43] = 0.0;
   out_4910558207785596021[44] = 0.0;
   out_4910558207785596021[45] = 0.0;
   out_4910558207785596021[46] = 0.0;
   out_4910558207785596021[47] = 0.0;
   out_4910558207785596021[48] = 0.0;
   out_4910558207785596021[49] = 0.0;
   out_4910558207785596021[50] = 0.0;
   out_4910558207785596021[51] = 0.0;
   out_4910558207785596021[52] = 0.0;
   out_4910558207785596021[53] = 0.0;
   out_4910558207785596021[54] = 0.0;
   out_4910558207785596021[55] = 0.0;
   out_4910558207785596021[56] = 0.0;
   out_4910558207785596021[57] = 1.0;
   out_4910558207785596021[58] = 0.0;
   out_4910558207785596021[59] = 0.0;
   out_4910558207785596021[60] = 0.0;
   out_4910558207785596021[61] = 0.0;
   out_4910558207785596021[62] = 0.0;
   out_4910558207785596021[63] = 0.0;
   out_4910558207785596021[64] = 0.0;
   out_4910558207785596021[65] = 0.0;
   out_4910558207785596021[66] = 0.0;
   out_4910558207785596021[67] = 0.0;
   out_4910558207785596021[68] = 0.0;
   out_4910558207785596021[69] = 0.0;
   out_4910558207785596021[70] = 0.0;
   out_4910558207785596021[71] = 0.0;
   out_4910558207785596021[72] = 0.0;
   out_4910558207785596021[73] = 0.0;
   out_4910558207785596021[74] = 0.0;
   out_4910558207785596021[75] = 0.0;
   out_4910558207785596021[76] = 1.0;
   out_4910558207785596021[77] = 0.0;
   out_4910558207785596021[78] = 0.0;
   out_4910558207785596021[79] = 0.0;
   out_4910558207785596021[80] = 0.0;
   out_4910558207785596021[81] = 0.0;
   out_4910558207785596021[82] = 0.0;
   out_4910558207785596021[83] = 0.0;
   out_4910558207785596021[84] = 0.0;
   out_4910558207785596021[85] = 0.0;
   out_4910558207785596021[86] = 0.0;
   out_4910558207785596021[87] = 0.0;
   out_4910558207785596021[88] = 0.0;
   out_4910558207785596021[89] = 0.0;
   out_4910558207785596021[90] = 0.0;
   out_4910558207785596021[91] = 0.0;
   out_4910558207785596021[92] = 0.0;
   out_4910558207785596021[93] = 0.0;
   out_4910558207785596021[94] = 0.0;
   out_4910558207785596021[95] = 1.0;
   out_4910558207785596021[96] = 0.0;
   out_4910558207785596021[97] = 0.0;
   out_4910558207785596021[98] = 0.0;
   out_4910558207785596021[99] = 0.0;
   out_4910558207785596021[100] = 0.0;
   out_4910558207785596021[101] = 0.0;
   out_4910558207785596021[102] = 0.0;
   out_4910558207785596021[103] = 0.0;
   out_4910558207785596021[104] = 0.0;
   out_4910558207785596021[105] = 0.0;
   out_4910558207785596021[106] = 0.0;
   out_4910558207785596021[107] = 0.0;
   out_4910558207785596021[108] = 0.0;
   out_4910558207785596021[109] = 0.0;
   out_4910558207785596021[110] = 0.0;
   out_4910558207785596021[111] = 0.0;
   out_4910558207785596021[112] = 0.0;
   out_4910558207785596021[113] = 0.0;
   out_4910558207785596021[114] = 1.0;
   out_4910558207785596021[115] = 0.0;
   out_4910558207785596021[116] = 0.0;
   out_4910558207785596021[117] = 0.0;
   out_4910558207785596021[118] = 0.0;
   out_4910558207785596021[119] = 0.0;
   out_4910558207785596021[120] = 0.0;
   out_4910558207785596021[121] = 0.0;
   out_4910558207785596021[122] = 0.0;
   out_4910558207785596021[123] = 0.0;
   out_4910558207785596021[124] = 0.0;
   out_4910558207785596021[125] = 0.0;
   out_4910558207785596021[126] = 0.0;
   out_4910558207785596021[127] = 0.0;
   out_4910558207785596021[128] = 0.0;
   out_4910558207785596021[129] = 0.0;
   out_4910558207785596021[130] = 0.0;
   out_4910558207785596021[131] = 0.0;
   out_4910558207785596021[132] = 0.0;
   out_4910558207785596021[133] = 1.0;
   out_4910558207785596021[134] = 0.0;
   out_4910558207785596021[135] = 0.0;
   out_4910558207785596021[136] = 0.0;
   out_4910558207785596021[137] = 0.0;
   out_4910558207785596021[138] = 0.0;
   out_4910558207785596021[139] = 0.0;
   out_4910558207785596021[140] = 0.0;
   out_4910558207785596021[141] = 0.0;
   out_4910558207785596021[142] = 0.0;
   out_4910558207785596021[143] = 0.0;
   out_4910558207785596021[144] = 0.0;
   out_4910558207785596021[145] = 0.0;
   out_4910558207785596021[146] = 0.0;
   out_4910558207785596021[147] = 0.0;
   out_4910558207785596021[148] = 0.0;
   out_4910558207785596021[149] = 0.0;
   out_4910558207785596021[150] = 0.0;
   out_4910558207785596021[151] = 0.0;
   out_4910558207785596021[152] = 1.0;
   out_4910558207785596021[153] = 0.0;
   out_4910558207785596021[154] = 0.0;
   out_4910558207785596021[155] = 0.0;
   out_4910558207785596021[156] = 0.0;
   out_4910558207785596021[157] = 0.0;
   out_4910558207785596021[158] = 0.0;
   out_4910558207785596021[159] = 0.0;
   out_4910558207785596021[160] = 0.0;
   out_4910558207785596021[161] = 0.0;
   out_4910558207785596021[162] = 0.0;
   out_4910558207785596021[163] = 0.0;
   out_4910558207785596021[164] = 0.0;
   out_4910558207785596021[165] = 0.0;
   out_4910558207785596021[166] = 0.0;
   out_4910558207785596021[167] = 0.0;
   out_4910558207785596021[168] = 0.0;
   out_4910558207785596021[169] = 0.0;
   out_4910558207785596021[170] = 0.0;
   out_4910558207785596021[171] = 1.0;
   out_4910558207785596021[172] = 0.0;
   out_4910558207785596021[173] = 0.0;
   out_4910558207785596021[174] = 0.0;
   out_4910558207785596021[175] = 0.0;
   out_4910558207785596021[176] = 0.0;
   out_4910558207785596021[177] = 0.0;
   out_4910558207785596021[178] = 0.0;
   out_4910558207785596021[179] = 0.0;
   out_4910558207785596021[180] = 0.0;
   out_4910558207785596021[181] = 0.0;
   out_4910558207785596021[182] = 0.0;
   out_4910558207785596021[183] = 0.0;
   out_4910558207785596021[184] = 0.0;
   out_4910558207785596021[185] = 0.0;
   out_4910558207785596021[186] = 0.0;
   out_4910558207785596021[187] = 0.0;
   out_4910558207785596021[188] = 0.0;
   out_4910558207785596021[189] = 0.0;
   out_4910558207785596021[190] = 1.0;
   out_4910558207785596021[191] = 0.0;
   out_4910558207785596021[192] = 0.0;
   out_4910558207785596021[193] = 0.0;
   out_4910558207785596021[194] = 0.0;
   out_4910558207785596021[195] = 0.0;
   out_4910558207785596021[196] = 0.0;
   out_4910558207785596021[197] = 0.0;
   out_4910558207785596021[198] = 0.0;
   out_4910558207785596021[199] = 0.0;
   out_4910558207785596021[200] = 0.0;
   out_4910558207785596021[201] = 0.0;
   out_4910558207785596021[202] = 0.0;
   out_4910558207785596021[203] = 0.0;
   out_4910558207785596021[204] = 0.0;
   out_4910558207785596021[205] = 0.0;
   out_4910558207785596021[206] = 0.0;
   out_4910558207785596021[207] = 0.0;
   out_4910558207785596021[208] = 0.0;
   out_4910558207785596021[209] = 1.0;
   out_4910558207785596021[210] = 0.0;
   out_4910558207785596021[211] = 0.0;
   out_4910558207785596021[212] = 0.0;
   out_4910558207785596021[213] = 0.0;
   out_4910558207785596021[214] = 0.0;
   out_4910558207785596021[215] = 0.0;
   out_4910558207785596021[216] = 0.0;
   out_4910558207785596021[217] = 0.0;
   out_4910558207785596021[218] = 0.0;
   out_4910558207785596021[219] = 0.0;
   out_4910558207785596021[220] = 0.0;
   out_4910558207785596021[221] = 0.0;
   out_4910558207785596021[222] = 0.0;
   out_4910558207785596021[223] = 0.0;
   out_4910558207785596021[224] = 0.0;
   out_4910558207785596021[225] = 0.0;
   out_4910558207785596021[226] = 0.0;
   out_4910558207785596021[227] = 0.0;
   out_4910558207785596021[228] = 1.0;
   out_4910558207785596021[229] = 0.0;
   out_4910558207785596021[230] = 0.0;
   out_4910558207785596021[231] = 0.0;
   out_4910558207785596021[232] = 0.0;
   out_4910558207785596021[233] = 0.0;
   out_4910558207785596021[234] = 0.0;
   out_4910558207785596021[235] = 0.0;
   out_4910558207785596021[236] = 0.0;
   out_4910558207785596021[237] = 0.0;
   out_4910558207785596021[238] = 0.0;
   out_4910558207785596021[239] = 0.0;
   out_4910558207785596021[240] = 0.0;
   out_4910558207785596021[241] = 0.0;
   out_4910558207785596021[242] = 0.0;
   out_4910558207785596021[243] = 0.0;
   out_4910558207785596021[244] = 0.0;
   out_4910558207785596021[245] = 0.0;
   out_4910558207785596021[246] = 0.0;
   out_4910558207785596021[247] = 1.0;
   out_4910558207785596021[248] = 0.0;
   out_4910558207785596021[249] = 0.0;
   out_4910558207785596021[250] = 0.0;
   out_4910558207785596021[251] = 0.0;
   out_4910558207785596021[252] = 0.0;
   out_4910558207785596021[253] = 0.0;
   out_4910558207785596021[254] = 0.0;
   out_4910558207785596021[255] = 0.0;
   out_4910558207785596021[256] = 0.0;
   out_4910558207785596021[257] = 0.0;
   out_4910558207785596021[258] = 0.0;
   out_4910558207785596021[259] = 0.0;
   out_4910558207785596021[260] = 0.0;
   out_4910558207785596021[261] = 0.0;
   out_4910558207785596021[262] = 0.0;
   out_4910558207785596021[263] = 0.0;
   out_4910558207785596021[264] = 0.0;
   out_4910558207785596021[265] = 0.0;
   out_4910558207785596021[266] = 1.0;
   out_4910558207785596021[267] = 0.0;
   out_4910558207785596021[268] = 0.0;
   out_4910558207785596021[269] = 0.0;
   out_4910558207785596021[270] = 0.0;
   out_4910558207785596021[271] = 0.0;
   out_4910558207785596021[272] = 0.0;
   out_4910558207785596021[273] = 0.0;
   out_4910558207785596021[274] = 0.0;
   out_4910558207785596021[275] = 0.0;
   out_4910558207785596021[276] = 0.0;
   out_4910558207785596021[277] = 0.0;
   out_4910558207785596021[278] = 0.0;
   out_4910558207785596021[279] = 0.0;
   out_4910558207785596021[280] = 0.0;
   out_4910558207785596021[281] = 0.0;
   out_4910558207785596021[282] = 0.0;
   out_4910558207785596021[283] = 0.0;
   out_4910558207785596021[284] = 0.0;
   out_4910558207785596021[285] = 1.0;
   out_4910558207785596021[286] = 0.0;
   out_4910558207785596021[287] = 0.0;
   out_4910558207785596021[288] = 0.0;
   out_4910558207785596021[289] = 0.0;
   out_4910558207785596021[290] = 0.0;
   out_4910558207785596021[291] = 0.0;
   out_4910558207785596021[292] = 0.0;
   out_4910558207785596021[293] = 0.0;
   out_4910558207785596021[294] = 0.0;
   out_4910558207785596021[295] = 0.0;
   out_4910558207785596021[296] = 0.0;
   out_4910558207785596021[297] = 0.0;
   out_4910558207785596021[298] = 0.0;
   out_4910558207785596021[299] = 0.0;
   out_4910558207785596021[300] = 0.0;
   out_4910558207785596021[301] = 0.0;
   out_4910558207785596021[302] = 0.0;
   out_4910558207785596021[303] = 0.0;
   out_4910558207785596021[304] = 1.0;
   out_4910558207785596021[305] = 0.0;
   out_4910558207785596021[306] = 0.0;
   out_4910558207785596021[307] = 0.0;
   out_4910558207785596021[308] = 0.0;
   out_4910558207785596021[309] = 0.0;
   out_4910558207785596021[310] = 0.0;
   out_4910558207785596021[311] = 0.0;
   out_4910558207785596021[312] = 0.0;
   out_4910558207785596021[313] = 0.0;
   out_4910558207785596021[314] = 0.0;
   out_4910558207785596021[315] = 0.0;
   out_4910558207785596021[316] = 0.0;
   out_4910558207785596021[317] = 0.0;
   out_4910558207785596021[318] = 0.0;
   out_4910558207785596021[319] = 0.0;
   out_4910558207785596021[320] = 0.0;
   out_4910558207785596021[321] = 0.0;
   out_4910558207785596021[322] = 0.0;
   out_4910558207785596021[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_4134314583775570029) {
   out_4134314583775570029[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_4134314583775570029[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_4134314583775570029[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_4134314583775570029[3] = dt*state[12] + state[3];
   out_4134314583775570029[4] = dt*state[13] + state[4];
   out_4134314583775570029[5] = dt*state[14] + state[5];
   out_4134314583775570029[6] = state[6];
   out_4134314583775570029[7] = state[7];
   out_4134314583775570029[8] = state[8];
   out_4134314583775570029[9] = state[9];
   out_4134314583775570029[10] = state[10];
   out_4134314583775570029[11] = state[11];
   out_4134314583775570029[12] = state[12];
   out_4134314583775570029[13] = state[13];
   out_4134314583775570029[14] = state[14];
   out_4134314583775570029[15] = state[15];
   out_4134314583775570029[16] = state[16];
   out_4134314583775570029[17] = state[17];
}
void F_fun(double *state, double dt, double *out_1979675229604151522) {
   out_1979675229604151522[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1979675229604151522[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1979675229604151522[2] = 0;
   out_1979675229604151522[3] = 0;
   out_1979675229604151522[4] = 0;
   out_1979675229604151522[5] = 0;
   out_1979675229604151522[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1979675229604151522[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1979675229604151522[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_1979675229604151522[9] = 0;
   out_1979675229604151522[10] = 0;
   out_1979675229604151522[11] = 0;
   out_1979675229604151522[12] = 0;
   out_1979675229604151522[13] = 0;
   out_1979675229604151522[14] = 0;
   out_1979675229604151522[15] = 0;
   out_1979675229604151522[16] = 0;
   out_1979675229604151522[17] = 0;
   out_1979675229604151522[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1979675229604151522[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1979675229604151522[20] = 0;
   out_1979675229604151522[21] = 0;
   out_1979675229604151522[22] = 0;
   out_1979675229604151522[23] = 0;
   out_1979675229604151522[24] = 0;
   out_1979675229604151522[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1979675229604151522[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_1979675229604151522[27] = 0;
   out_1979675229604151522[28] = 0;
   out_1979675229604151522[29] = 0;
   out_1979675229604151522[30] = 0;
   out_1979675229604151522[31] = 0;
   out_1979675229604151522[32] = 0;
   out_1979675229604151522[33] = 0;
   out_1979675229604151522[34] = 0;
   out_1979675229604151522[35] = 0;
   out_1979675229604151522[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1979675229604151522[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1979675229604151522[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1979675229604151522[39] = 0;
   out_1979675229604151522[40] = 0;
   out_1979675229604151522[41] = 0;
   out_1979675229604151522[42] = 0;
   out_1979675229604151522[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1979675229604151522[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_1979675229604151522[45] = 0;
   out_1979675229604151522[46] = 0;
   out_1979675229604151522[47] = 0;
   out_1979675229604151522[48] = 0;
   out_1979675229604151522[49] = 0;
   out_1979675229604151522[50] = 0;
   out_1979675229604151522[51] = 0;
   out_1979675229604151522[52] = 0;
   out_1979675229604151522[53] = 0;
   out_1979675229604151522[54] = 0;
   out_1979675229604151522[55] = 0;
   out_1979675229604151522[56] = 0;
   out_1979675229604151522[57] = 1;
   out_1979675229604151522[58] = 0;
   out_1979675229604151522[59] = 0;
   out_1979675229604151522[60] = 0;
   out_1979675229604151522[61] = 0;
   out_1979675229604151522[62] = 0;
   out_1979675229604151522[63] = 0;
   out_1979675229604151522[64] = 0;
   out_1979675229604151522[65] = 0;
   out_1979675229604151522[66] = dt;
   out_1979675229604151522[67] = 0;
   out_1979675229604151522[68] = 0;
   out_1979675229604151522[69] = 0;
   out_1979675229604151522[70] = 0;
   out_1979675229604151522[71] = 0;
   out_1979675229604151522[72] = 0;
   out_1979675229604151522[73] = 0;
   out_1979675229604151522[74] = 0;
   out_1979675229604151522[75] = 0;
   out_1979675229604151522[76] = 1;
   out_1979675229604151522[77] = 0;
   out_1979675229604151522[78] = 0;
   out_1979675229604151522[79] = 0;
   out_1979675229604151522[80] = 0;
   out_1979675229604151522[81] = 0;
   out_1979675229604151522[82] = 0;
   out_1979675229604151522[83] = 0;
   out_1979675229604151522[84] = 0;
   out_1979675229604151522[85] = dt;
   out_1979675229604151522[86] = 0;
   out_1979675229604151522[87] = 0;
   out_1979675229604151522[88] = 0;
   out_1979675229604151522[89] = 0;
   out_1979675229604151522[90] = 0;
   out_1979675229604151522[91] = 0;
   out_1979675229604151522[92] = 0;
   out_1979675229604151522[93] = 0;
   out_1979675229604151522[94] = 0;
   out_1979675229604151522[95] = 1;
   out_1979675229604151522[96] = 0;
   out_1979675229604151522[97] = 0;
   out_1979675229604151522[98] = 0;
   out_1979675229604151522[99] = 0;
   out_1979675229604151522[100] = 0;
   out_1979675229604151522[101] = 0;
   out_1979675229604151522[102] = 0;
   out_1979675229604151522[103] = 0;
   out_1979675229604151522[104] = dt;
   out_1979675229604151522[105] = 0;
   out_1979675229604151522[106] = 0;
   out_1979675229604151522[107] = 0;
   out_1979675229604151522[108] = 0;
   out_1979675229604151522[109] = 0;
   out_1979675229604151522[110] = 0;
   out_1979675229604151522[111] = 0;
   out_1979675229604151522[112] = 0;
   out_1979675229604151522[113] = 0;
   out_1979675229604151522[114] = 1;
   out_1979675229604151522[115] = 0;
   out_1979675229604151522[116] = 0;
   out_1979675229604151522[117] = 0;
   out_1979675229604151522[118] = 0;
   out_1979675229604151522[119] = 0;
   out_1979675229604151522[120] = 0;
   out_1979675229604151522[121] = 0;
   out_1979675229604151522[122] = 0;
   out_1979675229604151522[123] = 0;
   out_1979675229604151522[124] = 0;
   out_1979675229604151522[125] = 0;
   out_1979675229604151522[126] = 0;
   out_1979675229604151522[127] = 0;
   out_1979675229604151522[128] = 0;
   out_1979675229604151522[129] = 0;
   out_1979675229604151522[130] = 0;
   out_1979675229604151522[131] = 0;
   out_1979675229604151522[132] = 0;
   out_1979675229604151522[133] = 1;
   out_1979675229604151522[134] = 0;
   out_1979675229604151522[135] = 0;
   out_1979675229604151522[136] = 0;
   out_1979675229604151522[137] = 0;
   out_1979675229604151522[138] = 0;
   out_1979675229604151522[139] = 0;
   out_1979675229604151522[140] = 0;
   out_1979675229604151522[141] = 0;
   out_1979675229604151522[142] = 0;
   out_1979675229604151522[143] = 0;
   out_1979675229604151522[144] = 0;
   out_1979675229604151522[145] = 0;
   out_1979675229604151522[146] = 0;
   out_1979675229604151522[147] = 0;
   out_1979675229604151522[148] = 0;
   out_1979675229604151522[149] = 0;
   out_1979675229604151522[150] = 0;
   out_1979675229604151522[151] = 0;
   out_1979675229604151522[152] = 1;
   out_1979675229604151522[153] = 0;
   out_1979675229604151522[154] = 0;
   out_1979675229604151522[155] = 0;
   out_1979675229604151522[156] = 0;
   out_1979675229604151522[157] = 0;
   out_1979675229604151522[158] = 0;
   out_1979675229604151522[159] = 0;
   out_1979675229604151522[160] = 0;
   out_1979675229604151522[161] = 0;
   out_1979675229604151522[162] = 0;
   out_1979675229604151522[163] = 0;
   out_1979675229604151522[164] = 0;
   out_1979675229604151522[165] = 0;
   out_1979675229604151522[166] = 0;
   out_1979675229604151522[167] = 0;
   out_1979675229604151522[168] = 0;
   out_1979675229604151522[169] = 0;
   out_1979675229604151522[170] = 0;
   out_1979675229604151522[171] = 1;
   out_1979675229604151522[172] = 0;
   out_1979675229604151522[173] = 0;
   out_1979675229604151522[174] = 0;
   out_1979675229604151522[175] = 0;
   out_1979675229604151522[176] = 0;
   out_1979675229604151522[177] = 0;
   out_1979675229604151522[178] = 0;
   out_1979675229604151522[179] = 0;
   out_1979675229604151522[180] = 0;
   out_1979675229604151522[181] = 0;
   out_1979675229604151522[182] = 0;
   out_1979675229604151522[183] = 0;
   out_1979675229604151522[184] = 0;
   out_1979675229604151522[185] = 0;
   out_1979675229604151522[186] = 0;
   out_1979675229604151522[187] = 0;
   out_1979675229604151522[188] = 0;
   out_1979675229604151522[189] = 0;
   out_1979675229604151522[190] = 1;
   out_1979675229604151522[191] = 0;
   out_1979675229604151522[192] = 0;
   out_1979675229604151522[193] = 0;
   out_1979675229604151522[194] = 0;
   out_1979675229604151522[195] = 0;
   out_1979675229604151522[196] = 0;
   out_1979675229604151522[197] = 0;
   out_1979675229604151522[198] = 0;
   out_1979675229604151522[199] = 0;
   out_1979675229604151522[200] = 0;
   out_1979675229604151522[201] = 0;
   out_1979675229604151522[202] = 0;
   out_1979675229604151522[203] = 0;
   out_1979675229604151522[204] = 0;
   out_1979675229604151522[205] = 0;
   out_1979675229604151522[206] = 0;
   out_1979675229604151522[207] = 0;
   out_1979675229604151522[208] = 0;
   out_1979675229604151522[209] = 1;
   out_1979675229604151522[210] = 0;
   out_1979675229604151522[211] = 0;
   out_1979675229604151522[212] = 0;
   out_1979675229604151522[213] = 0;
   out_1979675229604151522[214] = 0;
   out_1979675229604151522[215] = 0;
   out_1979675229604151522[216] = 0;
   out_1979675229604151522[217] = 0;
   out_1979675229604151522[218] = 0;
   out_1979675229604151522[219] = 0;
   out_1979675229604151522[220] = 0;
   out_1979675229604151522[221] = 0;
   out_1979675229604151522[222] = 0;
   out_1979675229604151522[223] = 0;
   out_1979675229604151522[224] = 0;
   out_1979675229604151522[225] = 0;
   out_1979675229604151522[226] = 0;
   out_1979675229604151522[227] = 0;
   out_1979675229604151522[228] = 1;
   out_1979675229604151522[229] = 0;
   out_1979675229604151522[230] = 0;
   out_1979675229604151522[231] = 0;
   out_1979675229604151522[232] = 0;
   out_1979675229604151522[233] = 0;
   out_1979675229604151522[234] = 0;
   out_1979675229604151522[235] = 0;
   out_1979675229604151522[236] = 0;
   out_1979675229604151522[237] = 0;
   out_1979675229604151522[238] = 0;
   out_1979675229604151522[239] = 0;
   out_1979675229604151522[240] = 0;
   out_1979675229604151522[241] = 0;
   out_1979675229604151522[242] = 0;
   out_1979675229604151522[243] = 0;
   out_1979675229604151522[244] = 0;
   out_1979675229604151522[245] = 0;
   out_1979675229604151522[246] = 0;
   out_1979675229604151522[247] = 1;
   out_1979675229604151522[248] = 0;
   out_1979675229604151522[249] = 0;
   out_1979675229604151522[250] = 0;
   out_1979675229604151522[251] = 0;
   out_1979675229604151522[252] = 0;
   out_1979675229604151522[253] = 0;
   out_1979675229604151522[254] = 0;
   out_1979675229604151522[255] = 0;
   out_1979675229604151522[256] = 0;
   out_1979675229604151522[257] = 0;
   out_1979675229604151522[258] = 0;
   out_1979675229604151522[259] = 0;
   out_1979675229604151522[260] = 0;
   out_1979675229604151522[261] = 0;
   out_1979675229604151522[262] = 0;
   out_1979675229604151522[263] = 0;
   out_1979675229604151522[264] = 0;
   out_1979675229604151522[265] = 0;
   out_1979675229604151522[266] = 1;
   out_1979675229604151522[267] = 0;
   out_1979675229604151522[268] = 0;
   out_1979675229604151522[269] = 0;
   out_1979675229604151522[270] = 0;
   out_1979675229604151522[271] = 0;
   out_1979675229604151522[272] = 0;
   out_1979675229604151522[273] = 0;
   out_1979675229604151522[274] = 0;
   out_1979675229604151522[275] = 0;
   out_1979675229604151522[276] = 0;
   out_1979675229604151522[277] = 0;
   out_1979675229604151522[278] = 0;
   out_1979675229604151522[279] = 0;
   out_1979675229604151522[280] = 0;
   out_1979675229604151522[281] = 0;
   out_1979675229604151522[282] = 0;
   out_1979675229604151522[283] = 0;
   out_1979675229604151522[284] = 0;
   out_1979675229604151522[285] = 1;
   out_1979675229604151522[286] = 0;
   out_1979675229604151522[287] = 0;
   out_1979675229604151522[288] = 0;
   out_1979675229604151522[289] = 0;
   out_1979675229604151522[290] = 0;
   out_1979675229604151522[291] = 0;
   out_1979675229604151522[292] = 0;
   out_1979675229604151522[293] = 0;
   out_1979675229604151522[294] = 0;
   out_1979675229604151522[295] = 0;
   out_1979675229604151522[296] = 0;
   out_1979675229604151522[297] = 0;
   out_1979675229604151522[298] = 0;
   out_1979675229604151522[299] = 0;
   out_1979675229604151522[300] = 0;
   out_1979675229604151522[301] = 0;
   out_1979675229604151522[302] = 0;
   out_1979675229604151522[303] = 0;
   out_1979675229604151522[304] = 1;
   out_1979675229604151522[305] = 0;
   out_1979675229604151522[306] = 0;
   out_1979675229604151522[307] = 0;
   out_1979675229604151522[308] = 0;
   out_1979675229604151522[309] = 0;
   out_1979675229604151522[310] = 0;
   out_1979675229604151522[311] = 0;
   out_1979675229604151522[312] = 0;
   out_1979675229604151522[313] = 0;
   out_1979675229604151522[314] = 0;
   out_1979675229604151522[315] = 0;
   out_1979675229604151522[316] = 0;
   out_1979675229604151522[317] = 0;
   out_1979675229604151522[318] = 0;
   out_1979675229604151522[319] = 0;
   out_1979675229604151522[320] = 0;
   out_1979675229604151522[321] = 0;
   out_1979675229604151522[322] = 0;
   out_1979675229604151522[323] = 1;
}
void h_4(double *state, double *unused, double *out_6925004299644918834) {
   out_6925004299644918834[0] = state[6] + state[9];
   out_6925004299644918834[1] = state[7] + state[10];
   out_6925004299644918834[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_2331899550707524754) {
   out_2331899550707524754[0] = 0;
   out_2331899550707524754[1] = 0;
   out_2331899550707524754[2] = 0;
   out_2331899550707524754[3] = 0;
   out_2331899550707524754[4] = 0;
   out_2331899550707524754[5] = 0;
   out_2331899550707524754[6] = 1;
   out_2331899550707524754[7] = 0;
   out_2331899550707524754[8] = 0;
   out_2331899550707524754[9] = 1;
   out_2331899550707524754[10] = 0;
   out_2331899550707524754[11] = 0;
   out_2331899550707524754[12] = 0;
   out_2331899550707524754[13] = 0;
   out_2331899550707524754[14] = 0;
   out_2331899550707524754[15] = 0;
   out_2331899550707524754[16] = 0;
   out_2331899550707524754[17] = 0;
   out_2331899550707524754[18] = 0;
   out_2331899550707524754[19] = 0;
   out_2331899550707524754[20] = 0;
   out_2331899550707524754[21] = 0;
   out_2331899550707524754[22] = 0;
   out_2331899550707524754[23] = 0;
   out_2331899550707524754[24] = 0;
   out_2331899550707524754[25] = 1;
   out_2331899550707524754[26] = 0;
   out_2331899550707524754[27] = 0;
   out_2331899550707524754[28] = 1;
   out_2331899550707524754[29] = 0;
   out_2331899550707524754[30] = 0;
   out_2331899550707524754[31] = 0;
   out_2331899550707524754[32] = 0;
   out_2331899550707524754[33] = 0;
   out_2331899550707524754[34] = 0;
   out_2331899550707524754[35] = 0;
   out_2331899550707524754[36] = 0;
   out_2331899550707524754[37] = 0;
   out_2331899550707524754[38] = 0;
   out_2331899550707524754[39] = 0;
   out_2331899550707524754[40] = 0;
   out_2331899550707524754[41] = 0;
   out_2331899550707524754[42] = 0;
   out_2331899550707524754[43] = 0;
   out_2331899550707524754[44] = 1;
   out_2331899550707524754[45] = 0;
   out_2331899550707524754[46] = 0;
   out_2331899550707524754[47] = 1;
   out_2331899550707524754[48] = 0;
   out_2331899550707524754[49] = 0;
   out_2331899550707524754[50] = 0;
   out_2331899550707524754[51] = 0;
   out_2331899550707524754[52] = 0;
   out_2331899550707524754[53] = 0;
}
void h_10(double *state, double *unused, double *out_2244001747221534996) {
   out_2244001747221534996[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_2244001747221534996[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_2244001747221534996[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_8374609789614824796) {
   out_8374609789614824796[0] = 0;
   out_8374609789614824796[1] = 9.8100000000000005*cos(state[1]);
   out_8374609789614824796[2] = 0;
   out_8374609789614824796[3] = 0;
   out_8374609789614824796[4] = -state[8];
   out_8374609789614824796[5] = state[7];
   out_8374609789614824796[6] = 0;
   out_8374609789614824796[7] = state[5];
   out_8374609789614824796[8] = -state[4];
   out_8374609789614824796[9] = 0;
   out_8374609789614824796[10] = 0;
   out_8374609789614824796[11] = 0;
   out_8374609789614824796[12] = 1;
   out_8374609789614824796[13] = 0;
   out_8374609789614824796[14] = 0;
   out_8374609789614824796[15] = 1;
   out_8374609789614824796[16] = 0;
   out_8374609789614824796[17] = 0;
   out_8374609789614824796[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_8374609789614824796[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_8374609789614824796[20] = 0;
   out_8374609789614824796[21] = state[8];
   out_8374609789614824796[22] = 0;
   out_8374609789614824796[23] = -state[6];
   out_8374609789614824796[24] = -state[5];
   out_8374609789614824796[25] = 0;
   out_8374609789614824796[26] = state[3];
   out_8374609789614824796[27] = 0;
   out_8374609789614824796[28] = 0;
   out_8374609789614824796[29] = 0;
   out_8374609789614824796[30] = 0;
   out_8374609789614824796[31] = 1;
   out_8374609789614824796[32] = 0;
   out_8374609789614824796[33] = 0;
   out_8374609789614824796[34] = 1;
   out_8374609789614824796[35] = 0;
   out_8374609789614824796[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_8374609789614824796[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_8374609789614824796[38] = 0;
   out_8374609789614824796[39] = -state[7];
   out_8374609789614824796[40] = state[6];
   out_8374609789614824796[41] = 0;
   out_8374609789614824796[42] = state[4];
   out_8374609789614824796[43] = -state[3];
   out_8374609789614824796[44] = 0;
   out_8374609789614824796[45] = 0;
   out_8374609789614824796[46] = 0;
   out_8374609789614824796[47] = 0;
   out_8374609789614824796[48] = 0;
   out_8374609789614824796[49] = 0;
   out_8374609789614824796[50] = 1;
   out_8374609789614824796[51] = 0;
   out_8374609789614824796[52] = 0;
   out_8374609789614824796[53] = 1;
}
void h_13(double *state, double *unused, double *out_4818509095200357910) {
   out_4818509095200357910[0] = state[3];
   out_4818509095200357910[1] = state[4];
   out_4818509095200357910[2] = state[5];
}
void H_13(double *state, double *unused, double *out_6165655014010048778) {
   out_6165655014010048778[0] = 0;
   out_6165655014010048778[1] = 0;
   out_6165655014010048778[2] = 0;
   out_6165655014010048778[3] = 1;
   out_6165655014010048778[4] = 0;
   out_6165655014010048778[5] = 0;
   out_6165655014010048778[6] = 0;
   out_6165655014010048778[7] = 0;
   out_6165655014010048778[8] = 0;
   out_6165655014010048778[9] = 0;
   out_6165655014010048778[10] = 0;
   out_6165655014010048778[11] = 0;
   out_6165655014010048778[12] = 0;
   out_6165655014010048778[13] = 0;
   out_6165655014010048778[14] = 0;
   out_6165655014010048778[15] = 0;
   out_6165655014010048778[16] = 0;
   out_6165655014010048778[17] = 0;
   out_6165655014010048778[18] = 0;
   out_6165655014010048778[19] = 0;
   out_6165655014010048778[20] = 0;
   out_6165655014010048778[21] = 0;
   out_6165655014010048778[22] = 1;
   out_6165655014010048778[23] = 0;
   out_6165655014010048778[24] = 0;
   out_6165655014010048778[25] = 0;
   out_6165655014010048778[26] = 0;
   out_6165655014010048778[27] = 0;
   out_6165655014010048778[28] = 0;
   out_6165655014010048778[29] = 0;
   out_6165655014010048778[30] = 0;
   out_6165655014010048778[31] = 0;
   out_6165655014010048778[32] = 0;
   out_6165655014010048778[33] = 0;
   out_6165655014010048778[34] = 0;
   out_6165655014010048778[35] = 0;
   out_6165655014010048778[36] = 0;
   out_6165655014010048778[37] = 0;
   out_6165655014010048778[38] = 0;
   out_6165655014010048778[39] = 0;
   out_6165655014010048778[40] = 0;
   out_6165655014010048778[41] = 1;
   out_6165655014010048778[42] = 0;
   out_6165655014010048778[43] = 0;
   out_6165655014010048778[44] = 0;
   out_6165655014010048778[45] = 0;
   out_6165655014010048778[46] = 0;
   out_6165655014010048778[47] = 0;
   out_6165655014010048778[48] = 0;
   out_6165655014010048778[49] = 0;
   out_6165655014010048778[50] = 0;
   out_6165655014010048778[51] = 0;
   out_6165655014010048778[52] = 0;
   out_6165655014010048778[53] = 0;
}
void h_14(double *state, double *unused, double *out_689649390552950926) {
   out_689649390552950926[0] = state[6];
   out_689649390552950926[1] = state[7];
   out_689649390552950926[2] = state[8];
}
void H_14(double *state, double *unused, double *out_5414687983002897050) {
   out_5414687983002897050[0] = 0;
   out_5414687983002897050[1] = 0;
   out_5414687983002897050[2] = 0;
   out_5414687983002897050[3] = 0;
   out_5414687983002897050[4] = 0;
   out_5414687983002897050[5] = 0;
   out_5414687983002897050[6] = 1;
   out_5414687983002897050[7] = 0;
   out_5414687983002897050[8] = 0;
   out_5414687983002897050[9] = 0;
   out_5414687983002897050[10] = 0;
   out_5414687983002897050[11] = 0;
   out_5414687983002897050[12] = 0;
   out_5414687983002897050[13] = 0;
   out_5414687983002897050[14] = 0;
   out_5414687983002897050[15] = 0;
   out_5414687983002897050[16] = 0;
   out_5414687983002897050[17] = 0;
   out_5414687983002897050[18] = 0;
   out_5414687983002897050[19] = 0;
   out_5414687983002897050[20] = 0;
   out_5414687983002897050[21] = 0;
   out_5414687983002897050[22] = 0;
   out_5414687983002897050[23] = 0;
   out_5414687983002897050[24] = 0;
   out_5414687983002897050[25] = 1;
   out_5414687983002897050[26] = 0;
   out_5414687983002897050[27] = 0;
   out_5414687983002897050[28] = 0;
   out_5414687983002897050[29] = 0;
   out_5414687983002897050[30] = 0;
   out_5414687983002897050[31] = 0;
   out_5414687983002897050[32] = 0;
   out_5414687983002897050[33] = 0;
   out_5414687983002897050[34] = 0;
   out_5414687983002897050[35] = 0;
   out_5414687983002897050[36] = 0;
   out_5414687983002897050[37] = 0;
   out_5414687983002897050[38] = 0;
   out_5414687983002897050[39] = 0;
   out_5414687983002897050[40] = 0;
   out_5414687983002897050[41] = 0;
   out_5414687983002897050[42] = 0;
   out_5414687983002897050[43] = 0;
   out_5414687983002897050[44] = 1;
   out_5414687983002897050[45] = 0;
   out_5414687983002897050[46] = 0;
   out_5414687983002897050[47] = 0;
   out_5414687983002897050[48] = 0;
   out_5414687983002897050[49] = 0;
   out_5414687983002897050[50] = 0;
   out_5414687983002897050[51] = 0;
   out_5414687983002897050[52] = 0;
   out_5414687983002897050[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_7103916075550457098) {
  err_fun(nom_x, delta_x, out_7103916075550457098);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_5148278931307814556) {
  inv_err_fun(nom_x, true_x, out_5148278931307814556);
}
void pose_H_mod_fun(double *state, double *out_4910558207785596021) {
  H_mod_fun(state, out_4910558207785596021);
}
void pose_f_fun(double *state, double dt, double *out_4134314583775570029) {
  f_fun(state,  dt, out_4134314583775570029);
}
void pose_F_fun(double *state, double dt, double *out_1979675229604151522) {
  F_fun(state,  dt, out_1979675229604151522);
}
void pose_h_4(double *state, double *unused, double *out_6925004299644918834) {
  h_4(state, unused, out_6925004299644918834);
}
void pose_H_4(double *state, double *unused, double *out_2331899550707524754) {
  H_4(state, unused, out_2331899550707524754);
}
void pose_h_10(double *state, double *unused, double *out_2244001747221534996) {
  h_10(state, unused, out_2244001747221534996);
}
void pose_H_10(double *state, double *unused, double *out_8374609789614824796) {
  H_10(state, unused, out_8374609789614824796);
}
void pose_h_13(double *state, double *unused, double *out_4818509095200357910) {
  h_13(state, unused, out_4818509095200357910);
}
void pose_H_13(double *state, double *unused, double *out_6165655014010048778) {
  H_13(state, unused, out_6165655014010048778);
}
void pose_h_14(double *state, double *unused, double *out_689649390552950926) {
  h_14(state, unused, out_689649390552950926);
}
void pose_H_14(double *state, double *unused, double *out_5414687983002897050) {
  H_14(state, unused, out_5414687983002897050);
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
