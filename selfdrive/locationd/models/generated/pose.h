#pragma once
#include "rednose/helpers/ekf.h"
extern "C" {
void pose_update_4(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_10(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_13(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_update_14(double *in_x, double *in_P, double *in_z, double *in_R, double *in_ea);
void pose_err_fun(double *nom_x, double *delta_x, double *out_7103916075550457098);
void pose_inv_err_fun(double *nom_x, double *true_x, double *out_5148278931307814556);
void pose_H_mod_fun(double *state, double *out_4910558207785596021);
void pose_f_fun(double *state, double dt, double *out_4134314583775570029);
void pose_F_fun(double *state, double dt, double *out_1979675229604151522);
void pose_h_4(double *state, double *unused, double *out_6925004299644918834);
void pose_H_4(double *state, double *unused, double *out_2331899550707524754);
void pose_h_10(double *state, double *unused, double *out_2244001747221534996);
void pose_H_10(double *state, double *unused, double *out_8374609789614824796);
void pose_h_13(double *state, double *unused, double *out_4818509095200357910);
void pose_H_13(double *state, double *unused, double *out_6165655014010048778);
void pose_h_14(double *state, double *unused, double *out_689649390552950926);
void pose_H_14(double *state, double *unused, double *out_5414687983002897050);
void pose_predict(double *in_x, double *in_P, double *in_Q, double dt);
}