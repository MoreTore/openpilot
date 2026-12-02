#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_7358966372461207973);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_6312984371750486880);
void pose_H_mod_fun(double *state, double *out_224325017709947642);
void pose_f_fun(double *state, double dt, double *out_4868966658064403574);
void pose_F_fun(double *state, double dt, double *out_6608486148368464816);
void pose_h_4(double *state, double *unused, double *out_5850344940160978664);
void pose_H_4(double *state, double *unused, double *out_4928193367329133093);
void pose_h_10(double *state, double *unused, double *out_5794598721507360610);
void pose_H_10(double *state, double *unused, double *out_3433976201039055632);
void pose_h_13(double *state, double *unused, double *out_8195803620907140265);
void pose_H_13(double *state, double *unused, double *out_1094437904026609069);
void pose_h_14(double *state, double *unused, double *out_6470696105574936772);
void pose_H_14(double *state, double *unused, double *out_1845404935033760797);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}