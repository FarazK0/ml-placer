# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2018-2025, The OpenROAD Authors

sta::define_cmd_args "global_placement" {\
    [-skip_initial_place]\
    [-skip_nesterov_place]\
    [-timing_driven]\
    [-routability_driven]\
    [-disable_timing_driven]\
    [-disable_routability_driven]\
    [-incremental]\
    [-skip_io]\
    [-bin_grid_count grid_count]\
    [-bin_grid_count_2 grid_count_2]\
    [-use_ml_solver]\
    [-ml_model_path ml_model_path]\
    [-ml_lr_divisor ml_lr_divisor]\
    [-density target_density]\
    [-init_density_penalty init_density_penalty]\
    [-init_wirelength_coef init_wirelength_coef]\
    [-min_phi_coef min_phi_coef]\
    [-max_phi_coef max_phi_coef]\
    [-reference_hpwl reference_hpwl]\
    [-overflow overflow]\
    [-initial_place_max_iter initial_place_max_iter]\
    [-initial_place_max_fanout initial_place_max_fanout]\
    [-routability_use_grt]\
    [-routability_target_rc_metric routability_target_rc_metric]\
    [-routability_check_overflow routability_check_overflow]\
    [-routability_max_density routability_max_density]\
    [-routability_inflation_ratio_coef routability_inflation_ratio_coef]\
    [-routability_max_inflation_ratio routability_max_inflation_ratio]\
    [-routability_rc_coefficients routability_rc_coefficients]\
    [-keep_resize_below_overflow keep_resize_below_overflow]\
    [-timing_driven_net_reweight_overflow timing_driven_net_reweight_overflow]\
    [-timing_driven_net_weight_max timing_driven_net_weight_max]\
    [-timing_driven_nets_percentage timing_driven_nets_percentage]\
    [-pad_left pad_left]\
    [-pad_right pad_right]\
    [-disable_revert_if_diverge]\
    [-enable_routing_congestion]
}

proc global_placement { args } {
  sta::parse_key_args "global_placement" args \
    keys {-bin_grid_count -bin_grid_count_2 -ml_model_path -ml_lr_divisor \
      -density \
      -init_density_penalty -init_wirelength_coef \
      -min_phi_coef -max_phi_coef -overflow \
      -reference_hpwl \
      -initial_place_max_iter -initial_place_max_fanout \
      -routability_check_overflow \
      -routability_max_density \
      -routability_target_rc_metric \
      -routability_inflation_ratio_coef \
      -routability_max_inflation_ratio \
      -routability_rc_coefficients \
      -timing_driven_net_reweight_overflow \
      -timing_driven_net_weight_max \
      -timing_driven_nets_percentage \
      -keep_resize_below_overflow \
      -pad_left -pad_right} \
    flags {-skip_initial_place \
      -skip_nesterov_place \
      -use_ml_solver \
      -timing_driven \
      -disable_timing_driven \
      -routability_driven \
      -disable_routability_driven \
      -routability_use_grt \
      -skip_io \
      -incremental \
      -disable_revert_if_diverge \
      -enable_routing_congestion}

  sta::check_argc_eq0 "global_placement" $args

  if { [info exists keys(-density)] } {
    gpl::set_density_cmd $keys(-density)
  }

  if { [info exists keys(-bin_grid_count)] } {
    gpl::set_bin_grid_cnt_cmd $keys(-bin_grid_count) $keys(-bin_grid_count)
  }

  if { [info exists keys(-bin_grid_count_2)] } {
    gpl::set_bin_grid_cnt_2_cmd $keys(-bin_grid_count_2) $keys(-bin_grid_count_2)
  }

  if { [info exists flags(-use_ml_solver)] } {
    gpl::set_use_ml_solver_cmd 1
  }

  if { [info exists keys(-ml_model_path)] } {
    gpl::set_ml_model_path_cmd $keys(-ml_model_path)
  }

  if { [info exists keys(-ml_lr_divisor)] } {
    gpl::set_ml_lr_divisor_cmd $keys(-ml_lr_divisor)
  }

  if { [info exists keys(-overflow)] } {
    gpl::set_overflow_cmd $keys(-overflow)
  }

  if { [info exists keys(-init_density_penalty)] } {
    gpl::set_init_density_penalty_factor_cmd $keys(-init_density_penalty)
  }

  if { [info exists keys(-init_wirelength_coef)] } {
    gpl::set_init_wirelength_coef_cmd $keys(-init_wirelength_coef)
  }

  if { [info exists keys(-min_phi_coef)] } {
    gpl::set_min_phi_coef_cmd $keys(-min_phi_coef)
  }

  if { [info exists keys(-max_phi_coef)] } {
    gpl::set_max_phi_coef_cmd $keys(-max_phi_coef)
  }

  if { [info exists keys(-reference_hpwl)] } {
    gpl::set_reference_hpwl_cmd $keys(-reference_hpwl)
  }

  if { [info exists keys(-initial_place_max_iter)] } {
    gpl::set_initial_place_max_iter_cmd $keys(-initial_place_max_iter)
  }

  if { [info exists keys(-initial_place_max_fanout)] } {
    gpl::set_initial_place_max_fanout_cmd $keys(-initial_place_max_fanout)
  }

  if { [info exists flags(-timing_driven)] && ![info exists flags(-disable_timing_driven)] } {
    gpl::set_timing_driven_mode 1
  } else {
    gpl::set_timing_driven_mode 0
  }

  if { [info exists flags(-routability_driven)] && ![info exists flags(-disable_routability_driven)] } {
    gpl::set_routability_driven_mode 1
  } else {
    gpl::set_routability_driven_mode 0
  }

  if { [info exists flags(-routability_use_grt)] } {
    gpl::set_routability_use_grt 1
  }

  if { [info exists keys(-routability_check_overflow)] } {
    gpl::set_routability_check_overflow_cmd $keys(-routability_check_overflow)
  }

  if { [info exists keys(-routability_max_density)] } {
    gpl::set_routability_max_density_cmd $keys(-routability_max_density)
  }

  if { [info exists keys(-routability_target_rc_metric)] } {
    gpl::set_routability_target_rc_metric_cmd $keys(-routability_target_rc_metric)
  }

  if { [info exists keys(-routability_inflation_ratio_coef)] } {
    gpl::set_routability_inflation_ratio_coef_cmd $keys(-routability_inflation_ratio_coef)
  }

  if { [info exists keys(-routability_max_inflation_ratio)] } {
    gpl::set_routability_max_inflation_ratio_cmd $keys(-routability_max_inflation_ratio)
  }

  if { [info exists keys(-routability_rc_coefficients)] } {
    set coeffs $keys(-routability_rc_coefficients)
    gpl::set_routability_rc_coefficients_cmd [lindex $coeffs 0] [lindex $coeffs 1] \
      [lindex $coeffs 2] [lindex $coeffs 3]
  }

  if { [info exists keys(-keep_resize_below_overflow)] } {
    gpl::set_keep_resize_below_overflow_cmd $keys(-keep_resize_below_overflow)
  }

  if { [info exists keys(-timing_driven_net_reweight_overflow)] } {
    foreach overflow $keys(-timing_driven_net_reweight_overflow) {
      gpl::add_timing_net_reweight_overflow_cmd $overflow
    }
  }

  if { [info exists keys(-timing_driven_net_weight_max)] } {
    gpl::set_timing_driven_net_weight_max_cmd $keys(-timing_driven_net_weight_max)
  }

  if { [info exists flags(-skip_io)] } {
    gpl::set_skip_io_mode_cmd 1
  }

  if { [info exists flags(-disable_revert_if_diverge)] } {
    gpl::set_disable_revert_if_diverge 1
  }

  if { [info exists flags(-enable_routing_congestion)] } {
    gpl::set_enable_routing_congestion 1
  }

  if { [info exists keys(-pad_left)] } {
    gpl::set_pad_left_cmd $keys(-pad_left)
  }

  if { [info exists keys(-pad_right)] } {
    gpl::set_pad_right_cmd $keys(-pad_right)
  }

  if { [info exists flags(-incremental)] } {
    gpl::replace_incremental_place_cmd
  } else {
    if { ![info exists flags(-skip_initial_place)] } {
      gpl::replace_initial_place_cmd
    }
    if { ![info exists flags(-skip_nesterov_place)] } {
      gpl::replace_nesterov_place_cmd
    }
  }
  gpl::replace_reset_cmd
}

sta::define_cmd_args "cluster_flops" {\
    [-tray_weight tray_weight]\
    [-timing_weight timing_weight]\
    [-max_split_size max_split_size]\
    [-num_paths num_paths]\
}

proc cluster_flops { args } {
  sta::parse_key_args "cluster_flops" args \
    keys { -tray_weight -timing_weight -max_split_size -num_paths } \
    flags {}

  if { [ord::get_db_block] == "NULL" } {
    utl::error GPL 113 "No design block found."
  }

  set tray_weight 32.0
  set timing_weight 0.1
  set max_split_size 500
  set num_paths 0

  if { [info exists keys(-tray_weight)] } {
    set tray_weight $keys(-tray_weight)
  }

  if { [info exists keys(-timing_weight)] } {
    set timing_weight $keys(-timing_weight)
  }

  if { [info exists keys(-max_split_size)] } {
    set max_split_size $keys(-max_split_size)
  }

  if { [info exists keys(-num_paths)] } {
    set num_paths $keys(-num_paths)
  }

  gpl::replace_run_mbff_cmd $max_split_size $tray_weight $timing_weight $num_paths
}

proc global_placement_debug { args } {
  sta::parse_key_args "global_placement_debug" args \
    keys {-pause -update -inst -start_iter -images_path \
      -start_rudy -rudy_stride} \
    flags {-draw_bins -initial -generate_images} ;# checker off

  if { [ord::get_db_block] == "NULL" } {
    utl::error GPL 117 "No design block found."
  }

  set pause 10
  if { [info exists keys(-pause)] } {
    set pause $keys(-pause)
    sta::check_positive_integer "-pause" $pause
  }

  set update 10
  if { [info exists keys(-update)] } {
    set update $keys(-update)
    sta::check_positive_integer "-update" $update
  }

  set inst ""
  if { [info exists keys(-inst)] } {
    set inst $keys(-inst)
  }

  set start_iter 0
  if { [info exists keys(-start_iter)] } {
    set start_iter $keys(-start_iter)
    sta::check_positive_integer "-start_iter" $start_iter
  }

  set start_rudy 0
  if { [info exists keys(-start_rudy)] } {
    set start_rudy $keys(-start_rudy)
    sta::check_positive_integer "-start_rudy" $start_rudy
  }

  set rudy_stride 1
  if { [info exists keys(-rudy_stride)] } {
    set rudy_stride $keys(-rudy_stride)
    sta::check_positive_integer "-rudy_stride" $rudy_stride
  }

  set draw_bins [info exists flags(-draw_bins)]
  set initial [info exists flags(-initial)]
  set generate_images [info exists flags(-generate_images)]

  set images_path ""
  if { [info exists keys(-images_path)] } {
    set images_path $keys(-images_path)
  }

  gpl::set_debug_cmd $pause $update $draw_bins $initial \
    $inst $start_iter $start_rudy $rudy_stride $generate_images $images_path
}

sta::define_cmd_args "placement_cluster" {}

proc placement_cluster { args } {
  sta::parse_key_args "placement_cluster" args \
    keys {} \
    flags {}

  if { $args == {} } {
    utl::error GPL 94 "placement_cluster requires a list of instances."
  }

  if { [llength $args] == 1 } {
    set args [lindex $args 0]
  }

  set insts []
  foreach inst_name $args {
    lappend insts {*}[gpl::parse_inst_names placement_cluster $inst_name]
  }
  utl::info GPL 96 "Created placement cluster of [llength $insts] instances."

  gpl::placement_cluster_cmd $insts
}

namespace eval gpl {
proc get_global_placement_uniform_density { args } {
  if { [ord::get_db_block] == "NULL" } {
    utl::error GPL 114 "No design block found."
  }

  sta::parse_key_args "get_global_placement_uniform_density" args \
    keys { -pad_left -pad_right } \
    flags {} ;# checker off

  set uniform_density 0
  if { [ord::db_has_core_rows] } {
    sta::check_argc_eq0 "get_global_placement_uniform_density" $args

    set uniform_density [gpl::get_global_placement_uniform_density_cmd \
      [array get keys] [array get flags]]
    gpl::replace_reset_cmd
  } else {
    utl::error GPL 131 "No rows defined in design. Use initialize_floorplan to add rows."
  }
  return $uniform_density
}

proc parse_inst_names { cmd names } {
  set dbBlock [ord::get_db_block]
  set inst_list {}
  foreach inst [get_cells $names] {
    lappend inst_list [sta::sta_to_db_inst $inst]
  }

  if { [llength $inst_list] == 0 } {
    utl::error GPL 95 "Instances {$names} for $cmd command were not found."
  }

  return $inst_list
}
}