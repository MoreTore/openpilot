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
void err_fun(double *nom_x, double *delta_x, double *out_707919179412226572) {
   out_707919179412226572[0] = delta_x[0] + nom_x[0];
   out_707919179412226572[1] = delta_x[1] + nom_x[1];
   out_707919179412226572[2] = delta_x[2] + nom_x[2];
   out_707919179412226572[3] = delta_x[3] + nom_x[3];
   out_707919179412226572[4] = delta_x[4] + nom_x[4];
   out_707919179412226572[5] = delta_x[5] + nom_x[5];
   out_707919179412226572[6] = delta_x[6] + nom_x[6];
   out_707919179412226572[7] = delta_x[7] + nom_x[7];
   out_707919179412226572[8] = delta_x[8] + nom_x[8];
   out_707919179412226572[9] = delta_x[9] + nom_x[9];
   out_707919179412226572[10] = delta_x[10] + nom_x[10];
   out_707919179412226572[11] = delta_x[11] + nom_x[11];
   out_707919179412226572[12] = delta_x[12] + nom_x[12];
   out_707919179412226572[13] = delta_x[13] + nom_x[13];
   out_707919179412226572[14] = delta_x[14] + nom_x[14];
   out_707919179412226572[15] = delta_x[15] + nom_x[15];
   out_707919179412226572[16] = delta_x[16] + nom_x[16];
   out_707919179412226572[17] = delta_x[17] + nom_x[17];
}
void inv_err_fun(double *nom_x, double *true_x, double *out_1489142148611298393) {
   out_1489142148611298393[0] = -nom_x[0] + true_x[0];
   out_1489142148611298393[1] = -nom_x[1] + true_x[1];
   out_1489142148611298393[2] = -nom_x[2] + true_x[2];
   out_1489142148611298393[3] = -nom_x[3] + true_x[3];
   out_1489142148611298393[4] = -nom_x[4] + true_x[4];
   out_1489142148611298393[5] = -nom_x[5] + true_x[5];
   out_1489142148611298393[6] = -nom_x[6] + true_x[6];
   out_1489142148611298393[7] = -nom_x[7] + true_x[7];
   out_1489142148611298393[8] = -nom_x[8] + true_x[8];
   out_1489142148611298393[9] = -nom_x[9] + true_x[9];
   out_1489142148611298393[10] = -nom_x[10] + true_x[10];
   out_1489142148611298393[11] = -nom_x[11] + true_x[11];
   out_1489142148611298393[12] = -nom_x[12] + true_x[12];
   out_1489142148611298393[13] = -nom_x[13] + true_x[13];
   out_1489142148611298393[14] = -nom_x[14] + true_x[14];
   out_1489142148611298393[15] = -nom_x[15] + true_x[15];
   out_1489142148611298393[16] = -nom_x[16] + true_x[16];
   out_1489142148611298393[17] = -nom_x[17] + true_x[17];
}
void H_mod_fun(double *state, double *out_8140316963657787911) {
   out_8140316963657787911[0] = 1.0;
   out_8140316963657787911[1] = 0.0;
   out_8140316963657787911[2] = 0.0;
   out_8140316963657787911[3] = 0.0;
   out_8140316963657787911[4] = 0.0;
   out_8140316963657787911[5] = 0.0;
   out_8140316963657787911[6] = 0.0;
   out_8140316963657787911[7] = 0.0;
   out_8140316963657787911[8] = 0.0;
   out_8140316963657787911[9] = 0.0;
   out_8140316963657787911[10] = 0.0;
   out_8140316963657787911[11] = 0.0;
   out_8140316963657787911[12] = 0.0;
   out_8140316963657787911[13] = 0.0;
   out_8140316963657787911[14] = 0.0;
   out_8140316963657787911[15] = 0.0;
   out_8140316963657787911[16] = 0.0;
   out_8140316963657787911[17] = 0.0;
   out_8140316963657787911[18] = 0.0;
   out_8140316963657787911[19] = 1.0;
   out_8140316963657787911[20] = 0.0;
   out_8140316963657787911[21] = 0.0;
   out_8140316963657787911[22] = 0.0;
   out_8140316963657787911[23] = 0.0;
   out_8140316963657787911[24] = 0.0;
   out_8140316963657787911[25] = 0.0;
   out_8140316963657787911[26] = 0.0;
   out_8140316963657787911[27] = 0.0;
   out_8140316963657787911[28] = 0.0;
   out_8140316963657787911[29] = 0.0;
   out_8140316963657787911[30] = 0.0;
   out_8140316963657787911[31] = 0.0;
   out_8140316963657787911[32] = 0.0;
   out_8140316963657787911[33] = 0.0;
   out_8140316963657787911[34] = 0.0;
   out_8140316963657787911[35] = 0.0;
   out_8140316963657787911[36] = 0.0;
   out_8140316963657787911[37] = 0.0;
   out_8140316963657787911[38] = 1.0;
   out_8140316963657787911[39] = 0.0;
   out_8140316963657787911[40] = 0.0;
   out_8140316963657787911[41] = 0.0;
   out_8140316963657787911[42] = 0.0;
   out_8140316963657787911[43] = 0.0;
   out_8140316963657787911[44] = 0.0;
   out_8140316963657787911[45] = 0.0;
   out_8140316963657787911[46] = 0.0;
   out_8140316963657787911[47] = 0.0;
   out_8140316963657787911[48] = 0.0;
   out_8140316963657787911[49] = 0.0;
   out_8140316963657787911[50] = 0.0;
   out_8140316963657787911[51] = 0.0;
   out_8140316963657787911[52] = 0.0;
   out_8140316963657787911[53] = 0.0;
   out_8140316963657787911[54] = 0.0;
   out_8140316963657787911[55] = 0.0;
   out_8140316963657787911[56] = 0.0;
   out_8140316963657787911[57] = 1.0;
   out_8140316963657787911[58] = 0.0;
   out_8140316963657787911[59] = 0.0;
   out_8140316963657787911[60] = 0.0;
   out_8140316963657787911[61] = 0.0;
   out_8140316963657787911[62] = 0.0;
   out_8140316963657787911[63] = 0.0;
   out_8140316963657787911[64] = 0.0;
   out_8140316963657787911[65] = 0.0;
   out_8140316963657787911[66] = 0.0;
   out_8140316963657787911[67] = 0.0;
   out_8140316963657787911[68] = 0.0;
   out_8140316963657787911[69] = 0.0;
   out_8140316963657787911[70] = 0.0;
   out_8140316963657787911[71] = 0.0;
   out_8140316963657787911[72] = 0.0;
   out_8140316963657787911[73] = 0.0;
   out_8140316963657787911[74] = 0.0;
   out_8140316963657787911[75] = 0.0;
   out_8140316963657787911[76] = 1.0;
   out_8140316963657787911[77] = 0.0;
   out_8140316963657787911[78] = 0.0;
   out_8140316963657787911[79] = 0.0;
   out_8140316963657787911[80] = 0.0;
   out_8140316963657787911[81] = 0.0;
   out_8140316963657787911[82] = 0.0;
   out_8140316963657787911[83] = 0.0;
   out_8140316963657787911[84] = 0.0;
   out_8140316963657787911[85] = 0.0;
   out_8140316963657787911[86] = 0.0;
   out_8140316963657787911[87] = 0.0;
   out_8140316963657787911[88] = 0.0;
   out_8140316963657787911[89] = 0.0;
   out_8140316963657787911[90] = 0.0;
   out_8140316963657787911[91] = 0.0;
   out_8140316963657787911[92] = 0.0;
   out_8140316963657787911[93] = 0.0;
   out_8140316963657787911[94] = 0.0;
   out_8140316963657787911[95] = 1.0;
   out_8140316963657787911[96] = 0.0;
   out_8140316963657787911[97] = 0.0;
   out_8140316963657787911[98] = 0.0;
   out_8140316963657787911[99] = 0.0;
   out_8140316963657787911[100] = 0.0;
   out_8140316963657787911[101] = 0.0;
   out_8140316963657787911[102] = 0.0;
   out_8140316963657787911[103] = 0.0;
   out_8140316963657787911[104] = 0.0;
   out_8140316963657787911[105] = 0.0;
   out_8140316963657787911[106] = 0.0;
   out_8140316963657787911[107] = 0.0;
   out_8140316963657787911[108] = 0.0;
   out_8140316963657787911[109] = 0.0;
   out_8140316963657787911[110] = 0.0;
   out_8140316963657787911[111] = 0.0;
   out_8140316963657787911[112] = 0.0;
   out_8140316963657787911[113] = 0.0;
   out_8140316963657787911[114] = 1.0;
   out_8140316963657787911[115] = 0.0;
   out_8140316963657787911[116] = 0.0;
   out_8140316963657787911[117] = 0.0;
   out_8140316963657787911[118] = 0.0;
   out_8140316963657787911[119] = 0.0;
   out_8140316963657787911[120] = 0.0;
   out_8140316963657787911[121] = 0.0;
   out_8140316963657787911[122] = 0.0;
   out_8140316963657787911[123] = 0.0;
   out_8140316963657787911[124] = 0.0;
   out_8140316963657787911[125] = 0.0;
   out_8140316963657787911[126] = 0.0;
   out_8140316963657787911[127] = 0.0;
   out_8140316963657787911[128] = 0.0;
   out_8140316963657787911[129] = 0.0;
   out_8140316963657787911[130] = 0.0;
   out_8140316963657787911[131] = 0.0;
   out_8140316963657787911[132] = 0.0;
   out_8140316963657787911[133] = 1.0;
   out_8140316963657787911[134] = 0.0;
   out_8140316963657787911[135] = 0.0;
   out_8140316963657787911[136] = 0.0;
   out_8140316963657787911[137] = 0.0;
   out_8140316963657787911[138] = 0.0;
   out_8140316963657787911[139] = 0.0;
   out_8140316963657787911[140] = 0.0;
   out_8140316963657787911[141] = 0.0;
   out_8140316963657787911[142] = 0.0;
   out_8140316963657787911[143] = 0.0;
   out_8140316963657787911[144] = 0.0;
   out_8140316963657787911[145] = 0.0;
   out_8140316963657787911[146] = 0.0;
   out_8140316963657787911[147] = 0.0;
   out_8140316963657787911[148] = 0.0;
   out_8140316963657787911[149] = 0.0;
   out_8140316963657787911[150] = 0.0;
   out_8140316963657787911[151] = 0.0;
   out_8140316963657787911[152] = 1.0;
   out_8140316963657787911[153] = 0.0;
   out_8140316963657787911[154] = 0.0;
   out_8140316963657787911[155] = 0.0;
   out_8140316963657787911[156] = 0.0;
   out_8140316963657787911[157] = 0.0;
   out_8140316963657787911[158] = 0.0;
   out_8140316963657787911[159] = 0.0;
   out_8140316963657787911[160] = 0.0;
   out_8140316963657787911[161] = 0.0;
   out_8140316963657787911[162] = 0.0;
   out_8140316963657787911[163] = 0.0;
   out_8140316963657787911[164] = 0.0;
   out_8140316963657787911[165] = 0.0;
   out_8140316963657787911[166] = 0.0;
   out_8140316963657787911[167] = 0.0;
   out_8140316963657787911[168] = 0.0;
   out_8140316963657787911[169] = 0.0;
   out_8140316963657787911[170] = 0.0;
   out_8140316963657787911[171] = 1.0;
   out_8140316963657787911[172] = 0.0;
   out_8140316963657787911[173] = 0.0;
   out_8140316963657787911[174] = 0.0;
   out_8140316963657787911[175] = 0.0;
   out_8140316963657787911[176] = 0.0;
   out_8140316963657787911[177] = 0.0;
   out_8140316963657787911[178] = 0.0;
   out_8140316963657787911[179] = 0.0;
   out_8140316963657787911[180] = 0.0;
   out_8140316963657787911[181] = 0.0;
   out_8140316963657787911[182] = 0.0;
   out_8140316963657787911[183] = 0.0;
   out_8140316963657787911[184] = 0.0;
   out_8140316963657787911[185] = 0.0;
   out_8140316963657787911[186] = 0.0;
   out_8140316963657787911[187] = 0.0;
   out_8140316963657787911[188] = 0.0;
   out_8140316963657787911[189] = 0.0;
   out_8140316963657787911[190] = 1.0;
   out_8140316963657787911[191] = 0.0;
   out_8140316963657787911[192] = 0.0;
   out_8140316963657787911[193] = 0.0;
   out_8140316963657787911[194] = 0.0;
   out_8140316963657787911[195] = 0.0;
   out_8140316963657787911[196] = 0.0;
   out_8140316963657787911[197] = 0.0;
   out_8140316963657787911[198] = 0.0;
   out_8140316963657787911[199] = 0.0;
   out_8140316963657787911[200] = 0.0;
   out_8140316963657787911[201] = 0.0;
   out_8140316963657787911[202] = 0.0;
   out_8140316963657787911[203] = 0.0;
   out_8140316963657787911[204] = 0.0;
   out_8140316963657787911[205] = 0.0;
   out_8140316963657787911[206] = 0.0;
   out_8140316963657787911[207] = 0.0;
   out_8140316963657787911[208] = 0.0;
   out_8140316963657787911[209] = 1.0;
   out_8140316963657787911[210] = 0.0;
   out_8140316963657787911[211] = 0.0;
   out_8140316963657787911[212] = 0.0;
   out_8140316963657787911[213] = 0.0;
   out_8140316963657787911[214] = 0.0;
   out_8140316963657787911[215] = 0.0;
   out_8140316963657787911[216] = 0.0;
   out_8140316963657787911[217] = 0.0;
   out_8140316963657787911[218] = 0.0;
   out_8140316963657787911[219] = 0.0;
   out_8140316963657787911[220] = 0.0;
   out_8140316963657787911[221] = 0.0;
   out_8140316963657787911[222] = 0.0;
   out_8140316963657787911[223] = 0.0;
   out_8140316963657787911[224] = 0.0;
   out_8140316963657787911[225] = 0.0;
   out_8140316963657787911[226] = 0.0;
   out_8140316963657787911[227] = 0.0;
   out_8140316963657787911[228] = 1.0;
   out_8140316963657787911[229] = 0.0;
   out_8140316963657787911[230] = 0.0;
   out_8140316963657787911[231] = 0.0;
   out_8140316963657787911[232] = 0.0;
   out_8140316963657787911[233] = 0.0;
   out_8140316963657787911[234] = 0.0;
   out_8140316963657787911[235] = 0.0;
   out_8140316963657787911[236] = 0.0;
   out_8140316963657787911[237] = 0.0;
   out_8140316963657787911[238] = 0.0;
   out_8140316963657787911[239] = 0.0;
   out_8140316963657787911[240] = 0.0;
   out_8140316963657787911[241] = 0.0;
   out_8140316963657787911[242] = 0.0;
   out_8140316963657787911[243] = 0.0;
   out_8140316963657787911[244] = 0.0;
   out_8140316963657787911[245] = 0.0;
   out_8140316963657787911[246] = 0.0;
   out_8140316963657787911[247] = 1.0;
   out_8140316963657787911[248] = 0.0;
   out_8140316963657787911[249] = 0.0;
   out_8140316963657787911[250] = 0.0;
   out_8140316963657787911[251] = 0.0;
   out_8140316963657787911[252] = 0.0;
   out_8140316963657787911[253] = 0.0;
   out_8140316963657787911[254] = 0.0;
   out_8140316963657787911[255] = 0.0;
   out_8140316963657787911[256] = 0.0;
   out_8140316963657787911[257] = 0.0;
   out_8140316963657787911[258] = 0.0;
   out_8140316963657787911[259] = 0.0;
   out_8140316963657787911[260] = 0.0;
   out_8140316963657787911[261] = 0.0;
   out_8140316963657787911[262] = 0.0;
   out_8140316963657787911[263] = 0.0;
   out_8140316963657787911[264] = 0.0;
   out_8140316963657787911[265] = 0.0;
   out_8140316963657787911[266] = 1.0;
   out_8140316963657787911[267] = 0.0;
   out_8140316963657787911[268] = 0.0;
   out_8140316963657787911[269] = 0.0;
   out_8140316963657787911[270] = 0.0;
   out_8140316963657787911[271] = 0.0;
   out_8140316963657787911[272] = 0.0;
   out_8140316963657787911[273] = 0.0;
   out_8140316963657787911[274] = 0.0;
   out_8140316963657787911[275] = 0.0;
   out_8140316963657787911[276] = 0.0;
   out_8140316963657787911[277] = 0.0;
   out_8140316963657787911[278] = 0.0;
   out_8140316963657787911[279] = 0.0;
   out_8140316963657787911[280] = 0.0;
   out_8140316963657787911[281] = 0.0;
   out_8140316963657787911[282] = 0.0;
   out_8140316963657787911[283] = 0.0;
   out_8140316963657787911[284] = 0.0;
   out_8140316963657787911[285] = 1.0;
   out_8140316963657787911[286] = 0.0;
   out_8140316963657787911[287] = 0.0;
   out_8140316963657787911[288] = 0.0;
   out_8140316963657787911[289] = 0.0;
   out_8140316963657787911[290] = 0.0;
   out_8140316963657787911[291] = 0.0;
   out_8140316963657787911[292] = 0.0;
   out_8140316963657787911[293] = 0.0;
   out_8140316963657787911[294] = 0.0;
   out_8140316963657787911[295] = 0.0;
   out_8140316963657787911[296] = 0.0;
   out_8140316963657787911[297] = 0.0;
   out_8140316963657787911[298] = 0.0;
   out_8140316963657787911[299] = 0.0;
   out_8140316963657787911[300] = 0.0;
   out_8140316963657787911[301] = 0.0;
   out_8140316963657787911[302] = 0.0;
   out_8140316963657787911[303] = 0.0;
   out_8140316963657787911[304] = 1.0;
   out_8140316963657787911[305] = 0.0;
   out_8140316963657787911[306] = 0.0;
   out_8140316963657787911[307] = 0.0;
   out_8140316963657787911[308] = 0.0;
   out_8140316963657787911[309] = 0.0;
   out_8140316963657787911[310] = 0.0;
   out_8140316963657787911[311] = 0.0;
   out_8140316963657787911[312] = 0.0;
   out_8140316963657787911[313] = 0.0;
   out_8140316963657787911[314] = 0.0;
   out_8140316963657787911[315] = 0.0;
   out_8140316963657787911[316] = 0.0;
   out_8140316963657787911[317] = 0.0;
   out_8140316963657787911[318] = 0.0;
   out_8140316963657787911[319] = 0.0;
   out_8140316963657787911[320] = 0.0;
   out_8140316963657787911[321] = 0.0;
   out_8140316963657787911[322] = 0.0;
   out_8140316963657787911[323] = 1.0;
}
void f_fun(double *state, double dt, double *out_5672950649596249416) {
   out_5672950649596249416[0] = atan2((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), -(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]));
   out_5672950649596249416[1] = asin(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]));
   out_5672950649596249416[2] = atan2(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), -(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]));
   out_5672950649596249416[3] = dt*state[12] + state[3];
   out_5672950649596249416[4] = dt*state[13] + state[4];
   out_5672950649596249416[5] = dt*state[14] + state[5];
   out_5672950649596249416[6] = state[6];
   out_5672950649596249416[7] = state[7];
   out_5672950649596249416[8] = state[8];
   out_5672950649596249416[9] = state[9];
   out_5672950649596249416[10] = state[10];
   out_5672950649596249416[11] = state[11];
   out_5672950649596249416[12] = state[12];
   out_5672950649596249416[13] = state[13];
   out_5672950649596249416[14] = state[14];
   out_5672950649596249416[15] = state[15];
   out_5672950649596249416[16] = state[16];
   out_5672950649596249416[17] = state[17];
}
void F_fun(double *state, double dt, double *out_3569578250079638783) {
   out_3569578250079638783[0] = ((-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*cos(state[0])*cos(state[1]) - sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*cos(state[0])*cos(state[1]) - sin(dt*state[6])*sin(state[0])*cos(dt*state[7])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3569578250079638783[1] = ((-sin(dt*state[6])*sin(dt*state[8]) - sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*cos(state[1]) - (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*sin(state[1]) - sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(state[0]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*sin(state[1]) + (-sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) + sin(dt*state[8])*cos(dt*state[6]))*cos(state[1]) - sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(state[0]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3569578250079638783[2] = 0;
   out_3569578250079638783[3] = 0;
   out_3569578250079638783[4] = 0;
   out_3569578250079638783[5] = 0;
   out_3569578250079638783[6] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(dt*cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) - dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3569578250079638783[7] = (-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[6])*sin(dt*state[7])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[6])*sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) - dt*sin(dt*state[6])*sin(state[1])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + (-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))*(-dt*sin(dt*state[7])*cos(dt*state[6])*cos(state[0])*cos(state[1]) + dt*sin(dt*state[8])*sin(state[0])*cos(dt*state[6])*cos(dt*state[7])*cos(state[1]) - dt*sin(state[1])*cos(dt*state[6])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3569578250079638783[8] = ((dt*sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + dt*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (dt*sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]))*(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2)) + ((dt*sin(dt*state[6])*sin(dt*state[8]) + dt*sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (-dt*sin(dt*state[6])*cos(dt*state[8]) + dt*sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]))*(-(sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) + (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) - sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/(pow(-(sin(dt*state[6])*sin(dt*state[8]) + sin(dt*state[7])*cos(dt*state[6])*cos(dt*state[8]))*sin(state[1]) + (-sin(dt*state[6])*cos(dt*state[8]) + sin(dt*state[7])*sin(dt*state[8])*cos(dt*state[6]))*sin(state[0])*cos(state[1]) + cos(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2) + pow((sin(dt*state[6])*sin(dt*state[7])*sin(dt*state[8]) + cos(dt*state[6])*cos(dt*state[8]))*sin(state[0])*cos(state[1]) - (sin(dt*state[6])*sin(dt*state[7])*cos(dt*state[8]) - sin(dt*state[8])*cos(dt*state[6]))*sin(state[1]) + sin(dt*state[6])*cos(dt*state[7])*cos(state[0])*cos(state[1]), 2));
   out_3569578250079638783[9] = 0;
   out_3569578250079638783[10] = 0;
   out_3569578250079638783[11] = 0;
   out_3569578250079638783[12] = 0;
   out_3569578250079638783[13] = 0;
   out_3569578250079638783[14] = 0;
   out_3569578250079638783[15] = 0;
   out_3569578250079638783[16] = 0;
   out_3569578250079638783[17] = 0;
   out_3569578250079638783[18] = (-sin(dt*state[7])*sin(state[0])*cos(state[1]) - sin(dt*state[8])*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3569578250079638783[19] = (-sin(dt*state[7])*sin(state[1])*cos(state[0]) + sin(dt*state[8])*sin(state[0])*sin(state[1])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3569578250079638783[20] = 0;
   out_3569578250079638783[21] = 0;
   out_3569578250079638783[22] = 0;
   out_3569578250079638783[23] = 0;
   out_3569578250079638783[24] = 0;
   out_3569578250079638783[25] = (dt*sin(dt*state[7])*sin(dt*state[8])*sin(state[0])*cos(state[1]) - dt*sin(dt*state[7])*sin(state[1])*cos(dt*state[8]) + dt*cos(dt*state[7])*cos(state[0])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3569578250079638783[26] = (-dt*sin(dt*state[8])*sin(state[1])*cos(dt*state[7]) - dt*sin(state[0])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/sqrt(1 - pow(sin(dt*state[7])*cos(state[0])*cos(state[1]) - sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1]) + sin(state[1])*cos(dt*state[7])*cos(dt*state[8]), 2));
   out_3569578250079638783[27] = 0;
   out_3569578250079638783[28] = 0;
   out_3569578250079638783[29] = 0;
   out_3569578250079638783[30] = 0;
   out_3569578250079638783[31] = 0;
   out_3569578250079638783[32] = 0;
   out_3569578250079638783[33] = 0;
   out_3569578250079638783[34] = 0;
   out_3569578250079638783[35] = 0;
   out_3569578250079638783[36] = ((sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3569578250079638783[37] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-sin(dt*state[7])*sin(state[2])*cos(state[0])*cos(state[1]) + sin(dt*state[8])*sin(state[0])*sin(state[2])*cos(dt*state[7])*cos(state[1]) - sin(state[1])*sin(state[2])*cos(dt*state[7])*cos(dt*state[8]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(-sin(dt*state[7])*cos(state[0])*cos(state[1])*cos(state[2]) + sin(dt*state[8])*sin(state[0])*cos(dt*state[7])*cos(state[1])*cos(state[2]) - sin(state[1])*cos(dt*state[7])*cos(dt*state[8])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3569578250079638783[38] = ((-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (-sin(state[0])*sin(state[1])*sin(state[2]) - cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3569578250079638783[39] = 0;
   out_3569578250079638783[40] = 0;
   out_3569578250079638783[41] = 0;
   out_3569578250079638783[42] = 0;
   out_3569578250079638783[43] = (-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))*(dt*(sin(state[0])*cos(state[2]) - sin(state[1])*sin(state[2])*cos(state[0]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*sin(state[2])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + ((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))*(dt*(-sin(state[0])*sin(state[2]) - sin(state[1])*cos(state[0])*cos(state[2]))*cos(dt*state[7]) - dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[7])*sin(dt*state[8]) - dt*sin(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3569578250079638783[44] = (dt*(sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*sin(state[2])*cos(dt*state[7])*cos(state[1]))*(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2)) + (dt*(sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*cos(dt*state[7])*cos(dt*state[8]) - dt*sin(dt*state[8])*cos(dt*state[7])*cos(state[1])*cos(state[2]))*((-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) - (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) - sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]))/(pow(-(sin(state[0])*sin(state[2]) + sin(state[1])*cos(state[0])*cos(state[2]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*cos(state[2]) - sin(state[2])*cos(state[0]))*sin(dt*state[8])*cos(dt*state[7]) + cos(dt*state[7])*cos(dt*state[8])*cos(state[1])*cos(state[2]), 2) + pow(-(-sin(state[0])*cos(state[2]) + sin(state[1])*sin(state[2])*cos(state[0]))*sin(dt*state[7]) + (sin(state[0])*sin(state[1])*sin(state[2]) + cos(state[0])*cos(state[2]))*sin(dt*state[8])*cos(dt*state[7]) + sin(state[2])*cos(dt*state[7])*cos(dt*state[8])*cos(state[1]), 2));
   out_3569578250079638783[45] = 0;
   out_3569578250079638783[46] = 0;
   out_3569578250079638783[47] = 0;
   out_3569578250079638783[48] = 0;
   out_3569578250079638783[49] = 0;
   out_3569578250079638783[50] = 0;
   out_3569578250079638783[51] = 0;
   out_3569578250079638783[52] = 0;
   out_3569578250079638783[53] = 0;
   out_3569578250079638783[54] = 0;
   out_3569578250079638783[55] = 0;
   out_3569578250079638783[56] = 0;
   out_3569578250079638783[57] = 1;
   out_3569578250079638783[58] = 0;
   out_3569578250079638783[59] = 0;
   out_3569578250079638783[60] = 0;
   out_3569578250079638783[61] = 0;
   out_3569578250079638783[62] = 0;
   out_3569578250079638783[63] = 0;
   out_3569578250079638783[64] = 0;
   out_3569578250079638783[65] = 0;
   out_3569578250079638783[66] = dt;
   out_3569578250079638783[67] = 0;
   out_3569578250079638783[68] = 0;
   out_3569578250079638783[69] = 0;
   out_3569578250079638783[70] = 0;
   out_3569578250079638783[71] = 0;
   out_3569578250079638783[72] = 0;
   out_3569578250079638783[73] = 0;
   out_3569578250079638783[74] = 0;
   out_3569578250079638783[75] = 0;
   out_3569578250079638783[76] = 1;
   out_3569578250079638783[77] = 0;
   out_3569578250079638783[78] = 0;
   out_3569578250079638783[79] = 0;
   out_3569578250079638783[80] = 0;
   out_3569578250079638783[81] = 0;
   out_3569578250079638783[82] = 0;
   out_3569578250079638783[83] = 0;
   out_3569578250079638783[84] = 0;
   out_3569578250079638783[85] = dt;
   out_3569578250079638783[86] = 0;
   out_3569578250079638783[87] = 0;
   out_3569578250079638783[88] = 0;
   out_3569578250079638783[89] = 0;
   out_3569578250079638783[90] = 0;
   out_3569578250079638783[91] = 0;
   out_3569578250079638783[92] = 0;
   out_3569578250079638783[93] = 0;
   out_3569578250079638783[94] = 0;
   out_3569578250079638783[95] = 1;
   out_3569578250079638783[96] = 0;
   out_3569578250079638783[97] = 0;
   out_3569578250079638783[98] = 0;
   out_3569578250079638783[99] = 0;
   out_3569578250079638783[100] = 0;
   out_3569578250079638783[101] = 0;
   out_3569578250079638783[102] = 0;
   out_3569578250079638783[103] = 0;
   out_3569578250079638783[104] = dt;
   out_3569578250079638783[105] = 0;
   out_3569578250079638783[106] = 0;
   out_3569578250079638783[107] = 0;
   out_3569578250079638783[108] = 0;
   out_3569578250079638783[109] = 0;
   out_3569578250079638783[110] = 0;
   out_3569578250079638783[111] = 0;
   out_3569578250079638783[112] = 0;
   out_3569578250079638783[113] = 0;
   out_3569578250079638783[114] = 1;
   out_3569578250079638783[115] = 0;
   out_3569578250079638783[116] = 0;
   out_3569578250079638783[117] = 0;
   out_3569578250079638783[118] = 0;
   out_3569578250079638783[119] = 0;
   out_3569578250079638783[120] = 0;
   out_3569578250079638783[121] = 0;
   out_3569578250079638783[122] = 0;
   out_3569578250079638783[123] = 0;
   out_3569578250079638783[124] = 0;
   out_3569578250079638783[125] = 0;
   out_3569578250079638783[126] = 0;
   out_3569578250079638783[127] = 0;
   out_3569578250079638783[128] = 0;
   out_3569578250079638783[129] = 0;
   out_3569578250079638783[130] = 0;
   out_3569578250079638783[131] = 0;
   out_3569578250079638783[132] = 0;
   out_3569578250079638783[133] = 1;
   out_3569578250079638783[134] = 0;
   out_3569578250079638783[135] = 0;
   out_3569578250079638783[136] = 0;
   out_3569578250079638783[137] = 0;
   out_3569578250079638783[138] = 0;
   out_3569578250079638783[139] = 0;
   out_3569578250079638783[140] = 0;
   out_3569578250079638783[141] = 0;
   out_3569578250079638783[142] = 0;
   out_3569578250079638783[143] = 0;
   out_3569578250079638783[144] = 0;
   out_3569578250079638783[145] = 0;
   out_3569578250079638783[146] = 0;
   out_3569578250079638783[147] = 0;
   out_3569578250079638783[148] = 0;
   out_3569578250079638783[149] = 0;
   out_3569578250079638783[150] = 0;
   out_3569578250079638783[151] = 0;
   out_3569578250079638783[152] = 1;
   out_3569578250079638783[153] = 0;
   out_3569578250079638783[154] = 0;
   out_3569578250079638783[155] = 0;
   out_3569578250079638783[156] = 0;
   out_3569578250079638783[157] = 0;
   out_3569578250079638783[158] = 0;
   out_3569578250079638783[159] = 0;
   out_3569578250079638783[160] = 0;
   out_3569578250079638783[161] = 0;
   out_3569578250079638783[162] = 0;
   out_3569578250079638783[163] = 0;
   out_3569578250079638783[164] = 0;
   out_3569578250079638783[165] = 0;
   out_3569578250079638783[166] = 0;
   out_3569578250079638783[167] = 0;
   out_3569578250079638783[168] = 0;
   out_3569578250079638783[169] = 0;
   out_3569578250079638783[170] = 0;
   out_3569578250079638783[171] = 1;
   out_3569578250079638783[172] = 0;
   out_3569578250079638783[173] = 0;
   out_3569578250079638783[174] = 0;
   out_3569578250079638783[175] = 0;
   out_3569578250079638783[176] = 0;
   out_3569578250079638783[177] = 0;
   out_3569578250079638783[178] = 0;
   out_3569578250079638783[179] = 0;
   out_3569578250079638783[180] = 0;
   out_3569578250079638783[181] = 0;
   out_3569578250079638783[182] = 0;
   out_3569578250079638783[183] = 0;
   out_3569578250079638783[184] = 0;
   out_3569578250079638783[185] = 0;
   out_3569578250079638783[186] = 0;
   out_3569578250079638783[187] = 0;
   out_3569578250079638783[188] = 0;
   out_3569578250079638783[189] = 0;
   out_3569578250079638783[190] = 1;
   out_3569578250079638783[191] = 0;
   out_3569578250079638783[192] = 0;
   out_3569578250079638783[193] = 0;
   out_3569578250079638783[194] = 0;
   out_3569578250079638783[195] = 0;
   out_3569578250079638783[196] = 0;
   out_3569578250079638783[197] = 0;
   out_3569578250079638783[198] = 0;
   out_3569578250079638783[199] = 0;
   out_3569578250079638783[200] = 0;
   out_3569578250079638783[201] = 0;
   out_3569578250079638783[202] = 0;
   out_3569578250079638783[203] = 0;
   out_3569578250079638783[204] = 0;
   out_3569578250079638783[205] = 0;
   out_3569578250079638783[206] = 0;
   out_3569578250079638783[207] = 0;
   out_3569578250079638783[208] = 0;
   out_3569578250079638783[209] = 1;
   out_3569578250079638783[210] = 0;
   out_3569578250079638783[211] = 0;
   out_3569578250079638783[212] = 0;
   out_3569578250079638783[213] = 0;
   out_3569578250079638783[214] = 0;
   out_3569578250079638783[215] = 0;
   out_3569578250079638783[216] = 0;
   out_3569578250079638783[217] = 0;
   out_3569578250079638783[218] = 0;
   out_3569578250079638783[219] = 0;
   out_3569578250079638783[220] = 0;
   out_3569578250079638783[221] = 0;
   out_3569578250079638783[222] = 0;
   out_3569578250079638783[223] = 0;
   out_3569578250079638783[224] = 0;
   out_3569578250079638783[225] = 0;
   out_3569578250079638783[226] = 0;
   out_3569578250079638783[227] = 0;
   out_3569578250079638783[228] = 1;
   out_3569578250079638783[229] = 0;
   out_3569578250079638783[230] = 0;
   out_3569578250079638783[231] = 0;
   out_3569578250079638783[232] = 0;
   out_3569578250079638783[233] = 0;
   out_3569578250079638783[234] = 0;
   out_3569578250079638783[235] = 0;
   out_3569578250079638783[236] = 0;
   out_3569578250079638783[237] = 0;
   out_3569578250079638783[238] = 0;
   out_3569578250079638783[239] = 0;
   out_3569578250079638783[240] = 0;
   out_3569578250079638783[241] = 0;
   out_3569578250079638783[242] = 0;
   out_3569578250079638783[243] = 0;
   out_3569578250079638783[244] = 0;
   out_3569578250079638783[245] = 0;
   out_3569578250079638783[246] = 0;
   out_3569578250079638783[247] = 1;
   out_3569578250079638783[248] = 0;
   out_3569578250079638783[249] = 0;
   out_3569578250079638783[250] = 0;
   out_3569578250079638783[251] = 0;
   out_3569578250079638783[252] = 0;
   out_3569578250079638783[253] = 0;
   out_3569578250079638783[254] = 0;
   out_3569578250079638783[255] = 0;
   out_3569578250079638783[256] = 0;
   out_3569578250079638783[257] = 0;
   out_3569578250079638783[258] = 0;
   out_3569578250079638783[259] = 0;
   out_3569578250079638783[260] = 0;
   out_3569578250079638783[261] = 0;
   out_3569578250079638783[262] = 0;
   out_3569578250079638783[263] = 0;
   out_3569578250079638783[264] = 0;
   out_3569578250079638783[265] = 0;
   out_3569578250079638783[266] = 1;
   out_3569578250079638783[267] = 0;
   out_3569578250079638783[268] = 0;
   out_3569578250079638783[269] = 0;
   out_3569578250079638783[270] = 0;
   out_3569578250079638783[271] = 0;
   out_3569578250079638783[272] = 0;
   out_3569578250079638783[273] = 0;
   out_3569578250079638783[274] = 0;
   out_3569578250079638783[275] = 0;
   out_3569578250079638783[276] = 0;
   out_3569578250079638783[277] = 0;
   out_3569578250079638783[278] = 0;
   out_3569578250079638783[279] = 0;
   out_3569578250079638783[280] = 0;
   out_3569578250079638783[281] = 0;
   out_3569578250079638783[282] = 0;
   out_3569578250079638783[283] = 0;
   out_3569578250079638783[284] = 0;
   out_3569578250079638783[285] = 1;
   out_3569578250079638783[286] = 0;
   out_3569578250079638783[287] = 0;
   out_3569578250079638783[288] = 0;
   out_3569578250079638783[289] = 0;
   out_3569578250079638783[290] = 0;
   out_3569578250079638783[291] = 0;
   out_3569578250079638783[292] = 0;
   out_3569578250079638783[293] = 0;
   out_3569578250079638783[294] = 0;
   out_3569578250079638783[295] = 0;
   out_3569578250079638783[296] = 0;
   out_3569578250079638783[297] = 0;
   out_3569578250079638783[298] = 0;
   out_3569578250079638783[299] = 0;
   out_3569578250079638783[300] = 0;
   out_3569578250079638783[301] = 0;
   out_3569578250079638783[302] = 0;
   out_3569578250079638783[303] = 0;
   out_3569578250079638783[304] = 1;
   out_3569578250079638783[305] = 0;
   out_3569578250079638783[306] = 0;
   out_3569578250079638783[307] = 0;
   out_3569578250079638783[308] = 0;
   out_3569578250079638783[309] = 0;
   out_3569578250079638783[310] = 0;
   out_3569578250079638783[311] = 0;
   out_3569578250079638783[312] = 0;
   out_3569578250079638783[313] = 0;
   out_3569578250079638783[314] = 0;
   out_3569578250079638783[315] = 0;
   out_3569578250079638783[316] = 0;
   out_3569578250079638783[317] = 0;
   out_3569578250079638783[318] = 0;
   out_3569578250079638783[319] = 0;
   out_3569578250079638783[320] = 0;
   out_3569578250079638783[321] = 0;
   out_3569578250079638783[322] = 0;
   out_3569578250079638783[323] = 1;
}
void h_4(double *state, double *unused, double *out_3564816223901196973) {
   out_3564816223901196973[0] = state[6] + state[9];
   out_3564816223901196973[1] = state[7] + state[10];
   out_3564816223901196973[2] = state[8] + state[11];
}
void H_4(double *state, double *unused, double *out_2987798578618707176) {
   out_2987798578618707176[0] = 0;
   out_2987798578618707176[1] = 0;
   out_2987798578618707176[2] = 0;
   out_2987798578618707176[3] = 0;
   out_2987798578618707176[4] = 0;
   out_2987798578618707176[5] = 0;
   out_2987798578618707176[6] = 1;
   out_2987798578618707176[7] = 0;
   out_2987798578618707176[8] = 0;
   out_2987798578618707176[9] = 1;
   out_2987798578618707176[10] = 0;
   out_2987798578618707176[11] = 0;
   out_2987798578618707176[12] = 0;
   out_2987798578618707176[13] = 0;
   out_2987798578618707176[14] = 0;
   out_2987798578618707176[15] = 0;
   out_2987798578618707176[16] = 0;
   out_2987798578618707176[17] = 0;
   out_2987798578618707176[18] = 0;
   out_2987798578618707176[19] = 0;
   out_2987798578618707176[20] = 0;
   out_2987798578618707176[21] = 0;
   out_2987798578618707176[22] = 0;
   out_2987798578618707176[23] = 0;
   out_2987798578618707176[24] = 0;
   out_2987798578618707176[25] = 1;
   out_2987798578618707176[26] = 0;
   out_2987798578618707176[27] = 0;
   out_2987798578618707176[28] = 1;
   out_2987798578618707176[29] = 0;
   out_2987798578618707176[30] = 0;
   out_2987798578618707176[31] = 0;
   out_2987798578618707176[32] = 0;
   out_2987798578618707176[33] = 0;
   out_2987798578618707176[34] = 0;
   out_2987798578618707176[35] = 0;
   out_2987798578618707176[36] = 0;
   out_2987798578618707176[37] = 0;
   out_2987798578618707176[38] = 0;
   out_2987798578618707176[39] = 0;
   out_2987798578618707176[40] = 0;
   out_2987798578618707176[41] = 0;
   out_2987798578618707176[42] = 0;
   out_2987798578618707176[43] = 0;
   out_2987798578618707176[44] = 1;
   out_2987798578618707176[45] = 0;
   out_2987798578618707176[46] = 0;
   out_2987798578618707176[47] = 1;
   out_2987798578618707176[48] = 0;
   out_2987798578618707176[49] = 0;
   out_2987798578618707176[50] = 0;
   out_2987798578618707176[51] = 0;
   out_2987798578618707176[52] = 0;
   out_2987798578618707176[53] = 0;
}
void h_10(double *state, double *unused, double *out_2353847136483614617) {
   out_2353847136483614617[0] = 9.8100000000000005*sin(state[1]) - state[4]*state[8] + state[5]*state[7] + state[12] + state[15];
   out_2353847136483614617[1] = -9.8100000000000005*sin(state[0])*cos(state[1]) + state[3]*state[8] - state[5]*state[6] + state[13] + state[16];
   out_2353847136483614617[2] = -9.8100000000000005*cos(state[0])*cos(state[1]) - state[3]*state[7] + state[4]*state[6] + state[14] + state[17];
}
void H_10(double *state, double *unused, double *out_8424175728743766115) {
   out_8424175728743766115[0] = 0;
   out_8424175728743766115[1] = 9.8100000000000005*cos(state[1]);
   out_8424175728743766115[2] = 0;
   out_8424175728743766115[3] = 0;
   out_8424175728743766115[4] = -state[8];
   out_8424175728743766115[5] = state[7];
   out_8424175728743766115[6] = 0;
   out_8424175728743766115[7] = state[5];
   out_8424175728743766115[8] = -state[4];
   out_8424175728743766115[9] = 0;
   out_8424175728743766115[10] = 0;
   out_8424175728743766115[11] = 0;
   out_8424175728743766115[12] = 1;
   out_8424175728743766115[13] = 0;
   out_8424175728743766115[14] = 0;
   out_8424175728743766115[15] = 1;
   out_8424175728743766115[16] = 0;
   out_8424175728743766115[17] = 0;
   out_8424175728743766115[18] = -9.8100000000000005*cos(state[0])*cos(state[1]);
   out_8424175728743766115[19] = 9.8100000000000005*sin(state[0])*sin(state[1]);
   out_8424175728743766115[20] = 0;
   out_8424175728743766115[21] = state[8];
   out_8424175728743766115[22] = 0;
   out_8424175728743766115[23] = -state[6];
   out_8424175728743766115[24] = -state[5];
   out_8424175728743766115[25] = 0;
   out_8424175728743766115[26] = state[3];
   out_8424175728743766115[27] = 0;
   out_8424175728743766115[28] = 0;
   out_8424175728743766115[29] = 0;
   out_8424175728743766115[30] = 0;
   out_8424175728743766115[31] = 1;
   out_8424175728743766115[32] = 0;
   out_8424175728743766115[33] = 0;
   out_8424175728743766115[34] = 1;
   out_8424175728743766115[35] = 0;
   out_8424175728743766115[36] = 9.8100000000000005*sin(state[0])*cos(state[1]);
   out_8424175728743766115[37] = 9.8100000000000005*sin(state[1])*cos(state[0]);
   out_8424175728743766115[38] = 0;
   out_8424175728743766115[39] = -state[7];
   out_8424175728743766115[40] = state[6];
   out_8424175728743766115[41] = 0;
   out_8424175728743766115[42] = state[4];
   out_8424175728743766115[43] = -state[3];
   out_8424175728743766115[44] = 0;
   out_8424175728743766115[45] = 0;
   out_8424175728743766115[46] = 0;
   out_8424175728743766115[47] = 0;
   out_8424175728743766115[48] = 0;
   out_8424175728743766115[49] = 0;
   out_8424175728743766115[50] = 1;
   out_8424175728743766115[51] = 0;
   out_8424175728743766115[52] = 0;
   out_8424175728743766115[53] = 1;
}
void h_13(double *state, double *unused, double *out_2079557723964882202) {
   out_2079557723964882202[0] = state[3];
   out_2079557723964882202[1] = state[4];
   out_2079557723964882202[2] = state[5];
}
void H_13(double *state, double *unused, double *out_224475246713625625) {
   out_224475246713625625[0] = 0;
   out_224475246713625625[1] = 0;
   out_224475246713625625[2] = 0;
   out_224475246713625625[3] = 1;
   out_224475246713625625[4] = 0;
   out_224475246713625625[5] = 0;
   out_224475246713625625[6] = 0;
   out_224475246713625625[7] = 0;
   out_224475246713625625[8] = 0;
   out_224475246713625625[9] = 0;
   out_224475246713625625[10] = 0;
   out_224475246713625625[11] = 0;
   out_224475246713625625[12] = 0;
   out_224475246713625625[13] = 0;
   out_224475246713625625[14] = 0;
   out_224475246713625625[15] = 0;
   out_224475246713625625[16] = 0;
   out_224475246713625625[17] = 0;
   out_224475246713625625[18] = 0;
   out_224475246713625625[19] = 0;
   out_224475246713625625[20] = 0;
   out_224475246713625625[21] = 0;
   out_224475246713625625[22] = 1;
   out_224475246713625625[23] = 0;
   out_224475246713625625[24] = 0;
   out_224475246713625625[25] = 0;
   out_224475246713625625[26] = 0;
   out_224475246713625625[27] = 0;
   out_224475246713625625[28] = 0;
   out_224475246713625625[29] = 0;
   out_224475246713625625[30] = 0;
   out_224475246713625625[31] = 0;
   out_224475246713625625[32] = 0;
   out_224475246713625625[33] = 0;
   out_224475246713625625[34] = 0;
   out_224475246713625625[35] = 0;
   out_224475246713625625[36] = 0;
   out_224475246713625625[37] = 0;
   out_224475246713625625[38] = 0;
   out_224475246713625625[39] = 0;
   out_224475246713625625[40] = 0;
   out_224475246713625625[41] = 1;
   out_224475246713625625[42] = 0;
   out_224475246713625625[43] = 0;
   out_224475246713625625[44] = 0;
   out_224475246713625625[45] = 0;
   out_224475246713625625[46] = 0;
   out_224475246713625625[47] = 0;
   out_224475246713625625[48] = 0;
   out_224475246713625625[49] = 0;
   out_224475246713625625[50] = 0;
   out_224475246713625625[51] = 0;
   out_224475246713625625[52] = 0;
   out_224475246713625625[53] = 0;
}
void h_14(double *state, double *unused, double *out_3236828849086403441) {
   out_3236828849086403441[0] = state[6];
   out_3236828849086403441[1] = state[7];
   out_3236828849086403441[2] = state[8];
}
void H_14(double *state, double *unused, double *out_975442277720777353) {
   out_975442277720777353[0] = 0;
   out_975442277720777353[1] = 0;
   out_975442277720777353[2] = 0;
   out_975442277720777353[3] = 0;
   out_975442277720777353[4] = 0;
   out_975442277720777353[5] = 0;
   out_975442277720777353[6] = 1;
   out_975442277720777353[7] = 0;
   out_975442277720777353[8] = 0;
   out_975442277720777353[9] = 0;
   out_975442277720777353[10] = 0;
   out_975442277720777353[11] = 0;
   out_975442277720777353[12] = 0;
   out_975442277720777353[13] = 0;
   out_975442277720777353[14] = 0;
   out_975442277720777353[15] = 0;
   out_975442277720777353[16] = 0;
   out_975442277720777353[17] = 0;
   out_975442277720777353[18] = 0;
   out_975442277720777353[19] = 0;
   out_975442277720777353[20] = 0;
   out_975442277720777353[21] = 0;
   out_975442277720777353[22] = 0;
   out_975442277720777353[23] = 0;
   out_975442277720777353[24] = 0;
   out_975442277720777353[25] = 1;
   out_975442277720777353[26] = 0;
   out_975442277720777353[27] = 0;
   out_975442277720777353[28] = 0;
   out_975442277720777353[29] = 0;
   out_975442277720777353[30] = 0;
   out_975442277720777353[31] = 0;
   out_975442277720777353[32] = 0;
   out_975442277720777353[33] = 0;
   out_975442277720777353[34] = 0;
   out_975442277720777353[35] = 0;
   out_975442277720777353[36] = 0;
   out_975442277720777353[37] = 0;
   out_975442277720777353[38] = 0;
   out_975442277720777353[39] = 0;
   out_975442277720777353[40] = 0;
   out_975442277720777353[41] = 0;
   out_975442277720777353[42] = 0;
   out_975442277720777353[43] = 0;
   out_975442277720777353[44] = 1;
   out_975442277720777353[45] = 0;
   out_975442277720777353[46] = 0;
   out_975442277720777353[47] = 0;
   out_975442277720777353[48] = 0;
   out_975442277720777353[49] = 0;
   out_975442277720777353[50] = 0;
   out_975442277720777353[51] = 0;
   out_975442277720777353[52] = 0;
   out_975442277720777353[53] = 0;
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
void pose_err_fun(double *nom_x, double *delta_x, double *out_707919179412226572) {
  err_fun(nom_x, delta_x, out_707919179412226572);
}
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_1489142148611298393) {
  inv_err_fun(nom_x, true_x, out_1489142148611298393);
}
void pose_H_mod_fun(double *state, double *out_8140316963657787911) {
  H_mod_fun(state, out_8140316963657787911);
}
void pose_f_fun(double *state, double dt, double *out_5672950649596249416) {
  f_fun(state,  dt, out_5672950649596249416);
}
void pose_F_fun(double *state, double dt, double *out_3569578250079638783) {
  F_fun(state,  dt, out_3569578250079638783);
}
void pose_h_4(double *state, double *unused, double *out_3564816223901196973) {
  h_4(state, unused, out_3564816223901196973);
}
void pose_H_4(double *state, double *unused, double *out_2987798578618707176) {
  H_4(state, unused, out_2987798578618707176);
}
void pose_h_10(double *state, double *unused, double *out_2353847136483614617) {
  h_10(state, unused, out_2353847136483614617);
}
void pose_H_10(double *state, double *unused, double *out_8424175728743766115) {
  H_10(state, unused, out_8424175728743766115);
}
void pose_h_13(double *state, double *unused, double *out_2079557723964882202) {
  h_13(state, unused, out_2079557723964882202);
}
void pose_H_13(double *state, double *unused, double *out_224475246713625625) {
  H_13(state, unused, out_224475246713625625);
}
void pose_h_14(double *state, double *unused, double *out_3236828849086403441) {
  h_14(state, unused, out_3236828849086403441);
}
void pose_H_14(double *state, double *unused, double *out_975442277720777353) {
  H_14(state, unused, out_975442277720777353);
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
