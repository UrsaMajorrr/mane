#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include "mane/benchmarks.hpp"
#include "mane/cppn.hpp"
#include "mane/es_hyperneat.hpp"
#include "mane/hyperneat.hpp"
#include "mane/hypernetwork.hpp"
#include "mane/neat.hpp"
#include "mane/novelty.hpp"
#include "mane/robots.hpp"
#include "mane/strategies.hpp"

namespace nb = nanobind;
namespace mx = mlx::core;

NB_MODULE(_core, m) {
  m.doc() = "MANE: C++20/Metal functional neuroevolution core for MLX";

  // Ensure mlx.core is imported so mlx::core::array nanobind typecasters are registered.
  nb::module_::import_("mlx.core");

  // --------------------------------------------------------------------------
  // Fitness Shaping
  // --------------------------------------------------------------------------
  m.def(
      "centered_rank_shaping",
      &mane::centered_rank_shaping,
      nb::arg("fitness"),
      "Centered rank transform in [-0.5, +0.5].");
  m.def(
      "snes_utility_shaping",
      &mane::snes_utility_shaping,
      nb::arg("fitness"),
      "Canonical SNES log-utility fitness shaping.");
  m.def(
      "zscore_shaping",
      &mane::zscore_shaping,
      nb::arg("fitness"),
      nb::arg("eps") = 1e-8f,
      "Z-score fitness normalization.");

  // --------------------------------------------------------------------------
  // SimpleGA
  // --------------------------------------------------------------------------
  nb::class_<mane::SimpleGAConfig>(m, "SimpleGAConfig")
      .def(
          nb::init<int, int, float, float, float, float, float, float>(),
          nb::arg("num_dims"),
          nb::arg("popsize") = 64,
          nb::arg("sigma_init") = 0.1f,
          nb::arg("sigma_decay") = 0.999f,
          nb::arg("sigma_min") = 0.001f,
          nb::arg("elite_ratio") = 0.25f,
          nb::arg("crossover_rate") = 0.0f,
          nb::arg("init_std") = 0.1f)
      .def_rw("num_dims", &mane::SimpleGAConfig::num_dims)
      .def_rw("popsize", &mane::SimpleGAConfig::popsize)
      .def_rw("sigma_init", &mane::SimpleGAConfig::sigma_init)
      .def_rw("sigma_decay", &mane::SimpleGAConfig::sigma_decay)
      .def_rw("sigma_min", &mane::SimpleGAConfig::sigma_min)
      .def_rw("elite_ratio", &mane::SimpleGAConfig::elite_ratio)
      .def_rw("crossover_rate", &mane::SimpleGAConfig::crossover_rate)
      .def_rw("init_std", &mane::SimpleGAConfig::init_std);

  nb::class_<mane::SimpleGAState>(m, "SimpleGAState")
      .def_ro("population", &mane::SimpleGAState::population)
      .def_ro("best_params", &mane::SimpleGAState::best_params)
      .def_ro("best_fitness", &mane::SimpleGAState::best_fitness)
      .def_ro("sigma", &mane::SimpleGAState::sigma)
      .def_ro("generation", &mane::SimpleGAState::generation)
      .def_ro("rng_key", &mane::SimpleGAState::rng_key)
      .def("as_dict", [](const mane::SimpleGAState& s) {
        nb::dict d;
        d["population"] = s.population;
        d["best_params"] = s.best_params;
        d["best_fitness"] = s.best_fitness;
        d["sigma"] = s.sigma;
        d["generation"] = s.generation;
        d["rng_key"] = s.rng_key;
        return d;
      });

  m.def(
      "simple_ga_init",
      &mane::simple_ga_init,
      nb::arg("config"),
      nb::arg("seed") = 0,
      nb::arg("init_mean") = nb::none());
  m.def(
      "simple_ga_ask",
      &mane::simple_ga_ask,
      nb::arg("state"),
      nb::arg("config"));
  m.def(
      "simple_ga_tell",
      &mane::simple_ga_tell,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // OpenAI-ES
  // --------------------------------------------------------------------------
  nb::class_<mane::OpenAIESConfig>(m, "OpenAIESConfig")
      .def(
          nb::init<int, int, float, float, float, float, float, float, float, float, bool>(),
          nb::arg("num_dims"),
          nb::arg("popsize") = 64,
          nb::arg("sigma_init") = 0.1f,
          nb::arg("sigma_decay") = 0.999f,
          nb::arg("sigma_min") = 0.001f,
          nb::arg("lr") = 0.05f,
          nb::arg("beta1") = 0.9f,
          nb::arg("beta2") = 0.999f,
          nb::arg("eps") = 1e-8f,
          nb::arg("l2_decay") = 0.0f,
          nb::arg("use_rank_shaping") = true)
      .def_rw("num_dims", &mane::OpenAIESConfig::num_dims)
      .def_rw("popsize", &mane::OpenAIESConfig::popsize)
      .def_rw("sigma_init", &mane::OpenAIESConfig::sigma_init)
      .def_rw("sigma_decay", &mane::OpenAIESConfig::sigma_decay)
      .def_rw("sigma_min", &mane::OpenAIESConfig::sigma_min)
      .def_rw("lr", &mane::OpenAIESConfig::lr)
      .def_rw("beta1", &mane::OpenAIESConfig::beta1)
      .def_rw("beta2", &mane::OpenAIESConfig::beta2)
      .def_rw("eps", &mane::OpenAIESConfig::eps)
      .def_rw("l2_decay", &mane::OpenAIESConfig::l2_decay)
      .def_rw("use_rank_shaping", &mane::OpenAIESConfig::use_rank_shaping);

  nb::class_<mane::OpenAIESState>(m, "OpenAIESState")
      .def_ro("mean", &mane::OpenAIESState::mean)
      .def_ro("m", &mane::OpenAIESState::m)
      .def_ro("v", &mane::OpenAIESState::v)
      .def_ro("sigma", &mane::OpenAIESState::sigma)
      .def_ro("best_params", &mane::OpenAIESState::best_params)
      .def_ro("best_fitness", &mane::OpenAIESState::best_fitness)
      .def_ro("generation", &mane::OpenAIESState::generation)
      .def_ro("rng_key", &mane::OpenAIESState::rng_key)
      .def("as_dict", [](const mane::OpenAIESState& s) {
        nb::dict d;
        d["mean"] = s.mean;
        d["m"] = s.m;
        d["v"] = s.v;
        d["sigma"] = s.sigma;
        d["best_params"] = s.best_params;
        d["best_fitness"] = s.best_fitness;
        d["generation"] = s.generation;
        d["rng_key"] = s.rng_key;
        return d;
      });

  m.def(
      "openai_es_init",
      &mane::openai_es_init,
      nb::arg("config"),
      nb::arg("seed") = 0,
      nb::arg("init_mean") = nb::none());
  m.def(
      "openai_es_ask",
      &mane::openai_es_ask,
      nb::arg("state"),
      nb::arg("config"));
  m.def(
      "openai_es_tell",
      &mane::openai_es_tell,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // SNES
  // --------------------------------------------------------------------------
  nb::class_<mane::SNESConfig>(m, "SNESConfig")
      .def(
          nb::init<int, int, float, float, float, float, float>(),
          nb::arg("num_dims"),
          nb::arg("popsize") = 64,
          nb::arg("sigma_init") = 0.5f,
          nb::arg("sigma_min") = 1e-4f,
          nb::arg("sigma_max") = 10.0f,
          nb::arg("lr_mean") = 1.0f,
          nb::arg("lr_sigma") = -1.0f)
      .def_rw("num_dims", &mane::SNESConfig::num_dims)
      .def_rw("popsize", &mane::SNESConfig::popsize)
      .def_rw("sigma_init", &mane::SNESConfig::sigma_init)
      .def_rw("sigma_min", &mane::SNESConfig::sigma_min)
      .def_rw("sigma_max", &mane::SNESConfig::sigma_max)
      .def_rw("lr_mean", &mane::SNESConfig::lr_mean)
      .def_rw("lr_sigma", &mane::SNESConfig::lr_sigma);

  nb::class_<mane::SNESState>(m, "SNESState")
      .def_ro("mean", &mane::SNESState::mean)
      .def_ro("log_sigma", &mane::SNESState::log_sigma)
      .def_ro("best_params", &mane::SNESState::best_params)
      .def_ro("best_fitness", &mane::SNESState::best_fitness)
      .def_ro("generation", &mane::SNESState::generation)
      .def_ro("rng_key", &mane::SNESState::rng_key)
      .def("as_dict", [](const mane::SNESState& s) {
        nb::dict d;
        d["mean"] = s.mean;
        d["log_sigma"] = s.log_sigma;
        d["best_params"] = s.best_params;
        d["best_fitness"] = s.best_fitness;
        d["generation"] = s.generation;
        d["rng_key"] = s.rng_key;
        return d;
      });

  m.def(
      "snes_init",
      &mane::snes_init,
      nb::arg("config"),
      nb::arg("seed") = 0,
      nb::arg("init_mean") = nb::none());
  m.def(
      "snes_ask",
      &mane::snes_ask,
      nb::arg("state"),
      nb::arg("config"));
  m.def(
      "snes_tell",
      &mane::snes_tell,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // CMA-ES
  // --------------------------------------------------------------------------
  nb::class_<mane::CMAESConfig>(m, "CMAESConfig")
      .def(
          nb::init<int, int, float, float, float, float, float, float, bool, int>(),
          nb::arg("num_dims"),
          nb::arg("popsize") = 0,
          nb::arg("sigma_init") = 0.5f,
          nb::arg("sigma_min") = 1e-6f,
          nb::arg("sigma_max") = 1e6f,
          nb::arg("elite_ratio") = 0.5f,
          nb::arg("c_m") = 1.0f,
          nb::arg("eig_eps") = 1e-12f,
          nb::arg("antithetic") = false,
          nb::arg("eig_interval") = 0)
      .def_rw("num_dims", &mane::CMAESConfig::num_dims)
      .def_rw("popsize", &mane::CMAESConfig::popsize)
      .def_rw("sigma_init", &mane::CMAESConfig::sigma_init)
      .def_rw("sigma_min", &mane::CMAESConfig::sigma_min)
      .def_rw("sigma_max", &mane::CMAESConfig::sigma_max)
      .def_rw("elite_ratio", &mane::CMAESConfig::elite_ratio)
      .def_rw("c_m", &mane::CMAESConfig::c_m)
      .def_rw("eig_eps", &mane::CMAESConfig::eig_eps)
      .def_rw("antithetic", &mane::CMAESConfig::antithetic)
      .def_rw("eig_interval", &mane::CMAESConfig::eig_interval);

  nb::class_<mane::CMAESState>(m, "CMAESState")
      .def_ro("mean", &mane::CMAESState::mean)
      .def_ro("sigma", &mane::CMAESState::sigma)
      .def_ro("p_sigma", &mane::CMAESState::p_sigma)
      .def_ro("p_c", &mane::CMAESState::p_c)
      .def_ro("C", &mane::CMAESState::C)
      .def_ro("B", &mane::CMAESState::B)
      .def_ro("D", &mane::CMAESState::D)
      .def_ro("invsqrtC", &mane::CMAESState::invsqrtC)
      .def_ro("best_params", &mane::CMAESState::best_params)
      .def_ro("best_fitness", &mane::CMAESState::best_fitness)
      .def_ro("generation", &mane::CMAESState::generation)
      .def_ro("rng_key", &mane::CMAESState::rng_key)
      .def("as_dict", [](const mane::CMAESState& s) {
        nb::dict d;
        d["mean"] = s.mean;
        d["sigma"] = s.sigma;
        d["p_sigma"] = s.p_sigma;
        d["p_c"] = s.p_c;
        d["C"] = s.C;
        d["B"] = s.B;
        d["D"] = s.D;
        d["invsqrtC"] = s.invsqrtC;
        d["best_params"] = s.best_params;
        d["best_fitness"] = s.best_fitness;
        d["generation"] = s.generation;
        d["rng_key"] = s.rng_key;
        return d;
      });

  m.def(
      "cma_es_default_popsize",
      &mane::cma_es_default_popsize,
      nb::arg("num_dims"),
      "Hansen default population size: 4 + floor(3 * ln(num_dims)).");
  m.def(
      "cma_es_init",
      &mane::cma_es_init,
      nb::arg("config"),
      nb::arg("seed") = 0,
      nb::arg("init_mean") = nb::none());
  m.def(
      "cma_es_ask",
      &mane::cma_es_ask,
      nb::arg("state"),
      nb::arg("config"));
  m.def(
      "cma_es_tell",
      &mane::cma_es_tell,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // Benchmarks & Vectorized CartPole
  // --------------------------------------------------------------------------
  m.def("sphere_fitness", &mane::sphere_fitness, nb::arg("x"));
  m.def("rosenbrock_fitness", &mane::rosenbrock_fitness, nb::arg("x"));
  m.def("rastrigin_fitness", &mane::rastrigin_fitness, nb::arg("x"));

  nb::class_<mane::CartPoleState>(m, "CartPoleState")
      .def_ro("obs", &mane::CartPoleState::obs)
      .def_ro("done", &mane::CartPoleState::done)
      .def_ro("total_reward", &mane::CartPoleState::total_reward)
      .def_ro("steps", &mane::CartPoleState::steps)
      .def("as_dict", [](const mane::CartPoleState& s) {
        nb::dict d;
        d["obs"] = s.obs;
        d["done"] = s.done;
        d["total_reward"] = s.total_reward;
        d["steps"] = s.steps;
        return d;
      });

  m.def(
      "cartpole_reset",
      &mane::cartpole_reset,
      nb::arg("batch_size"),
      nb::arg("rng_key"));
  m.def(
      "cartpole_step",
      &mane::cartpole_step,
      nb::arg("state"),
      nb::arg("action"));
  m.def(
      "mlp_num_params",
      &mane::mlp_num_params,
      nb::arg("layer_sizes"));
  m.def(
      "batched_mlp_forward",
      &mane::batched_mlp_forward,
      nb::arg("params"),
      nb::arg("x"),
      nb::arg("layer_sizes"));
  m.def(
      "cartpole_rollout_mlp",
      &mane::cartpole_rollout_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 500);

  nb::class_<mane::MultiAgentPursuitTrajectory>(m, "MultiAgentPursuitTrajectory")
      .def_ro("agent_positions", &mane::MultiAgentPursuitTrajectory::agent_positions)
      .def_ro("prey_positions", &mane::MultiAgentPursuitTrajectory::prey_positions)
      .def_ro("captured", &mane::MultiAgentPursuitTrajectory::captured)
      .def_ro("capture_step", &mane::MultiAgentPursuitTrajectory::capture_step)
      .def_ro("total_return", &mane::MultiAgentPursuitTrajectory::total_return);

  m.def(
      "multiagent_pursuit_rollout",
      &mane::multiagent_pursuit_rollout,
      nb::arg("team_params"),
      nb::arg("layer_sizes"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 160);
  m.def(
      "multiagent_pursuit_record",
      &mane::multiagent_pursuit_record,
      nb::arg("team_params"),
      nb::arg("layer_sizes"),
      nb::arg("rng_key"),
      nb::arg("max_steps") = 160);

  // --------------------------------------------------------------------------
  // NEAT (Topology-Evolving NeuroEvolution with Fused Metal CSR Evaluation)
  // --------------------------------------------------------------------------
  nb::enum_<mane::NeatNodeType>(m, "NeatNodeType")
      .value("Input", mane::NeatNodeType::Input)
      .value("Hidden", mane::NeatNodeType::Hidden)
      .value("Output", mane::NeatNodeType::Output);

  nb::enum_<mane::NeatActivation>(m, "NeatActivation")
      .value("Identity", mane::NeatActivation::Identity)
      .value("Tanh", mane::NeatActivation::Tanh)
      .value("Sigmoid", mane::NeatActivation::Sigmoid)
      .value("ReLU", mane::NeatActivation::ReLU)
      .value("Sin", mane::NeatActivation::Sin)
      .value("Gaussian", mane::NeatActivation::Gaussian)
      .value("Abs", mane::NeatActivation::Abs)
      .value("Cos", mane::NeatActivation::Cos)
      .value("Square", mane::NeatActivation::Square)
      .value("Step", mane::NeatActivation::Step)
      .value("Hat", mane::NeatActivation::Hat);

  nb::class_<mane::NeatNodeGene>(m, "NeatNodeGene")
      .def(nb::init<>())
      .def_rw("id", &mane::NeatNodeGene::id)
      .def_rw("type", &mane::NeatNodeGene::type)
      .def_rw("bias", &mane::NeatNodeGene::bias)
      .def_rw("activation", &mane::NeatNodeGene::activation);

  nb::class_<mane::NeatConnGene>(m, "NeatConnGene")
      .def(nb::init<>())
      .def_rw("in_node", &mane::NeatConnGene::in_node)
      .def_rw("out_node", &mane::NeatConnGene::out_node)
      .def_rw("weight", &mane::NeatConnGene::weight)
      .def_rw("enabled", &mane::NeatConnGene::enabled)
      .def_rw("innovation", &mane::NeatConnGene::innovation);

  nb::class_<mane::NeatGenome>(m, "NeatGenome")
      .def_prop_ro(
          "nodes",
          [](const mane::NeatGenome& g) { return g.nodes; },
          nb::rv_policy::copy)
      .def_prop_ro(
          "connections",
          [](const mane::NeatGenome& g) { return g.connections; },
          nb::rv_policy::copy)
      .def_ro("fitness", &mane::NeatGenome::fitness)
      .def_ro("species_id", &mane::NeatGenome::species_id)
      .def_prop_ro("num_hidden", &mane::NeatGenome::num_hidden)
      .def_prop_ro("num_enabled_connections", &mane::NeatGenome::num_enabled_connections);

  nb::class_<mane::NeatConfig>(m, "NeatConfig")
      .def(nb::init<>())
      .def_rw("num_inputs", &mane::NeatConfig::num_inputs)
      .def_rw("num_outputs", &mane::NeatConfig::num_outputs)
      .def_rw("popsize", &mane::NeatConfig::popsize)
      .def_rw("max_nodes", &mane::NeatConfig::max_nodes)
      .def_rw("max_conns", &mane::NeatConfig::max_conns)
      .def_rw("hidden_activation", &mane::NeatConfig::hidden_activation)
      .def_rw("output_activation", &mane::NeatConfig::output_activation)
      .def_rw("allowed_hidden_activations", &mane::NeatConfig::allowed_hidden_activations)
      .def_rw("activation_mutate_rate", &mane::NeatConfig::activation_mutate_rate)
      .def_rw("initial_full_connect", &mane::NeatConfig::initial_full_connect)
      .def_rw("weight_init_std", &mane::NeatConfig::weight_init_std)
      .def_rw("weight_mutate_rate", &mane::NeatConfig::weight_mutate_rate)
      .def_rw("weight_perturb_rate", &mane::NeatConfig::weight_perturb_rate)
      .def_rw("weight_mutate_power", &mane::NeatConfig::weight_mutate_power)
      .def_rw("weight_clamp", &mane::NeatConfig::weight_clamp)
      .def_rw("bias_mutate_rate", &mane::NeatConfig::bias_mutate_rate)
      .def_rw("bias_mutate_power", &mane::NeatConfig::bias_mutate_power)
      .def_rw("bias_clamp", &mane::NeatConfig::bias_clamp)
      .def_rw("add_node_rate", &mane::NeatConfig::add_node_rate)
      .def_rw("add_conn_rate", &mane::NeatConfig::add_conn_rate)
      .def_rw("toggle_conn_rate", &mane::NeatConfig::toggle_conn_rate)
      .def_rw("crossover_rate", &mane::NeatConfig::crossover_rate)
      .def_rw("disable_inherited_rate", &mane::NeatConfig::disable_inherited_rate)
      .def_rw("survival_threshold", &mane::NeatConfig::survival_threshold)
      .def_rw("species_elitism", &mane::NeatConfig::species_elitism)
      .def_rw("c1_excess", &mane::NeatConfig::c1_excess)
      .def_rw("c2_disjoint", &mane::NeatConfig::c2_disjoint)
      .def_rw("c3_weight", &mane::NeatConfig::c3_weight)
      .def_rw("compat_threshold", &mane::NeatConfig::compat_threshold)
      .def_rw("target_species", &mane::NeatConfig::target_species)
      .def_rw("compat_step", &mane::NeatConfig::compat_step)
      .def_rw("max_stagnation", &mane::NeatConfig::max_stagnation);

  nb::class_<mane::NeatBatch>(m, "NeatBatch")
      .def_ro("node_bias", &mane::NeatBatch::node_bias)
      .def_ro("node_act", &mane::NeatBatch::node_act)
      .def_ro("node_count", &mane::NeatBatch::node_count)
      .def_ro("edge_start", &mane::NeatBatch::edge_start)
      .def_ro("edge_end", &mane::NeatBatch::edge_end)
      .def_ro("edge_src", &mane::NeatBatch::edge_src)
      .def_ro("edge_weight", &mane::NeatBatch::edge_weight)
      .def_ro("popsize", &mane::NeatBatch::popsize)
      .def_ro("num_inputs", &mane::NeatBatch::num_inputs)
      .def_ro("num_outputs", &mane::NeatBatch::num_outputs)
      .def_ro("max_nodes", &mane::NeatBatch::max_nodes)
      .def_ro("max_conns", &mane::NeatBatch::max_conns);

  nb::class_<mane::NeatState>(m, "NeatState")
      .def_prop_ro(
          "population",
          [](const mane::NeatState& s) { return s.population; },
          nb::rv_policy::copy)
      .def_prop_ro(
          "best_genome",
          [](const mane::NeatState& s) { return s.best_genome; },
          nb::rv_policy::copy)
      .def_ro("best_fitness", &mane::NeatState::best_fitness)
      .def_ro("generation", &mane::NeatState::generation)
      .def_ro("compat_threshold", &mane::NeatState::compat_threshold)
      .def_prop_ro("num_species", [](const mane::NeatState& s) {
        return static_cast<int>(s.species.size());
      })
      .def_prop_ro("species_sizes", [](const mane::NeatState& s) {
        std::vector<int> sizes;
        sizes.reserve(s.species.size());
        for (const auto& sp : s.species) sizes.push_back(static_cast<int>(sp.member_indices.size()));
        return sizes;
      });

  m.def("neat_init", &mane::neat_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("neat_compile_batch", &mane::neat_compile_batch, nb::arg("genomes"), nb::arg("config"));
  m.def(
      "neat_compile_state",
      [](const mane::NeatState& s, const mane::NeatConfig& c) {
        return mane::neat_compile_batch(s.population, c);
      },
      nb::arg("state"),
      nb::arg("config"));
  m.def("neat_ask", &mane::neat_ask, nb::arg("state"), nb::arg("config"));
  m.def("neat_tell", &mane::neat_tell, nb::arg("state"), nb::arg("fitness"), nb::arg("config"));
  m.def("neat_tell_inplace", &mane::neat_tell_inplace, nb::arg("state"), nb::arg("fitness"), nb::arg("config"));
  m.def(
      "neat_compatibility_distance",
      &mane::neat_compatibility_distance,
      nb::arg("a"),
      nb::arg("b"),
      nb::arg("config"));
  m.def("neat_forward", &mane::neat_forward, nb::arg("batch"), nb::arg("x"));
  m.def(
      "neat_cartpole_rollout",
      &mane::neat_cartpole_rollout,
      nb::arg("batch"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 500);

  // --------------------------------------------------------------------------
  // HyperNEAT (CPPN-Encoded Geometric Substrate NeuroEvolution)
  // --------------------------------------------------------------------------
  nb::class_<mane::HyperNeatSubstrate>(m, "HyperNeatSubstrate")
      .def_ro("layer_sizes", &mane::HyperNeatSubstrate::layer_sizes)
      .def_ro("coord_dim", &mane::HyperNeatSubstrate::coord_dim)
      .def_ro("cppn_input_dim", &mane::HyperNeatSubstrate::cppn_input_dim)
      .def_ro("num_params", &mane::HyperNeatSubstrate::num_params)
      .def_ro("include_distance", &mane::HyperNeatSubstrate::include_distance)
      .def_ro("query_bias", &mane::HyperNeatSubstrate::query_bias)
      .def_ro("use_leo", &mane::HyperNeatSubstrate::use_leo)
      .def_ro("weight_threshold", &mane::HyperNeatSubstrate::weight_threshold)
      .def_ro("weight_scale", &mane::HyperNeatSubstrate::weight_scale)
      .def_ro("bias_scale", &mane::HyperNeatSubstrate::bias_scale)
      .def_ro("queries", &mane::HyperNeatSubstrate::queries)
      .def_ro("is_bias", &mane::HyperNeatSubstrate::is_bias);

  m.def(
      "hyperneat_make_substrate",
      &mane::hyperneat_make_substrate,
      nb::arg("layer_coords"),
      nb::arg("include_distance") = true,
      nb::arg("query_bias") = true,
      nb::arg("use_leo") = false,
      nb::arg("weight_threshold") = 0.2f,
      nb::arg("weight_scale") = 3.0f,
      nb::arg("bias_scale") = 1.0f);
  m.def(
      "hyperneat_decode",
      &mane::hyperneat_decode,
      nb::arg("cppn_batch"),
      nb::arg("substrate"));
  m.def(
      "hyperneat_substrate_forward",
      &mane::hyperneat_substrate_forward,
      nb::arg("params"),
      nb::arg("x"),
      nb::arg("layer_sizes"),
      nb::arg("output_activation") = mane::NeatActivation::Identity);

  // --------------------------------------------------------------------------
  // Multiagent HyperNEAT (Single-CPPN Heterogeneous Team Encoding)
  // --------------------------------------------------------------------------
  nb::class_<mane::MultiAgentSubstrate>(m, "MultiAgentSubstrate")
      .def_ro("layer_sizes", &mane::MultiAgentSubstrate::layer_sizes)
      .def_ro("num_agents", &mane::MultiAgentSubstrate::num_agents)
      .def_ro("coord_dim", &mane::MultiAgentSubstrate::coord_dim)
      .def_ro("agent_coord_dim", &mane::MultiAgentSubstrate::agent_coord_dim)
      .def_ro("cppn_input_dim", &mane::MultiAgentSubstrate::cppn_input_dim)
      .def_ro("params_per_agent", &mane::MultiAgentSubstrate::params_per_agent)
      .def_ro("total_params", &mane::MultiAgentSubstrate::total_params)
      .def_ro("include_distance", &mane::MultiAgentSubstrate::include_distance)
      .def_ro("query_bias", &mane::MultiAgentSubstrate::query_bias)
      .def_ro("use_leo", &mane::MultiAgentSubstrate::use_leo)
      .def_ro("weight_threshold", &mane::MultiAgentSubstrate::weight_threshold)
      .def_ro("weight_scale", &mane::MultiAgentSubstrate::weight_scale)
      .def_ro("bias_scale", &mane::MultiAgentSubstrate::bias_scale)
      .def_ro("agent_coords", &mane::MultiAgentSubstrate::agent_coords)
      .def_ro("queries", &mane::MultiAgentSubstrate::queries)
      .def_ro("is_bias", &mane::MultiAgentSubstrate::is_bias);

  m.def(
      "hyperneat_make_multiagent_substrate",
      &mane::hyperneat_make_multiagent_substrate,
      nb::arg("layer_coords"),
      nb::arg("agent_coords"),
      nb::arg("include_distance") = true,
      nb::arg("query_bias") = true,
      nb::arg("use_leo") = false,
      nb::arg("weight_threshold") = 0.2f,
      nb::arg("weight_scale") = 3.0f,
      nb::arg("bias_scale") = 1.0f);
  m.def(
      "hyperneat_decode_multiagent",
      &mane::hyperneat_decode_multiagent,
      nb::arg("cppn_batch"),
      nb::arg("substrate"));
  m.def(
      "hyperneat_multiagent_forward",
      &mane::hyperneat_multiagent_forward,
      nb::arg("team_params"),
      nb::arg("x"),
      nb::arg("layer_sizes"),
      nb::arg("output_activation") = mane::NeatActivation::Identity);

  // --------------------------------------------------------------------------
  // ES-HyperNEAT (Evolvable Substrate HyperNEAT, Risi & Stanley 2010 / 2012)
  // --------------------------------------------------------------------------
  nb::class_<mane::ESHyperNeatConfig>(m, "ESHyperNeatConfig")
      .def(nb::init<>())
      .def_rw("initial_depth", &mane::ESHyperNeatConfig::initial_depth)
      .def_rw("max_depth", &mane::ESHyperNeatConfig::max_depth)
      .def_rw("division_threshold", &mane::ESHyperNeatConfig::division_threshold)
      .def_rw("variance_threshold", &mane::ESHyperNeatConfig::variance_threshold)
      .def_rw("band_threshold", &mane::ESHyperNeatConfig::band_threshold)
      .def_rw("iteration_level", &mane::ESHyperNeatConfig::iteration_level)
      .def_rw("max_hidden_nodes", &mane::ESHyperNeatConfig::max_hidden_nodes)
      .def_rw("max_conns", &mane::ESHyperNeatConfig::max_conns)
      .def_rw("include_distance", &mane::ESHyperNeatConfig::include_distance)
      .def_rw("query_bias", &mane::ESHyperNeatConfig::query_bias)
      .def_rw("allow_direct_connections", &mane::ESHyperNeatConfig::allow_direct_connections)
      .def_rw("weight_threshold", &mane::ESHyperNeatConfig::weight_threshold)
      .def_rw("weight_scale", &mane::ESHyperNeatConfig::weight_scale)
      .def_rw("bias_scale", &mane::ESHyperNeatConfig::bias_scale)
      .def_rw("hidden_activation", &mane::ESHyperNeatConfig::hidden_activation)
      .def_rw("output_activation", &mane::ESHyperNeatConfig::output_activation);

  nb::class_<mane::ESQuadRect>(m, "ESQuadRect")
      .def_ro("cx", &mane::ESQuadRect::cx)
      .def_ro("cy", &mane::ESQuadRect::cy)
      .def_ro("half_width", &mane::ESQuadRect::half_width)
      .def_ro("value", &mane::ESQuadRect::value)
      .def_ro("depth", &mane::ESQuadRect::depth);

  nb::class_<mane::ESSubstratePhenotype>(m, "ESSubstratePhenotype")
      .def_prop_ro(
          "genome",
          [](const mane::ESSubstratePhenotype& p) { return p.genome; },
          nb::rv_policy::copy)
      .def_ro("input_coords", &mane::ESSubstratePhenotype::input_coords)
      .def_ro("hidden_coords", &mane::ESSubstratePhenotype::hidden_coords)
      .def_ro("output_coords", &mane::ESSubstratePhenotype::output_coords)
      .def_ro("quad_rects", &mane::ESSubstratePhenotype::quad_rects)
      .def_prop_ro("num_hidden", &mane::ESSubstratePhenotype::num_hidden)
      .def_prop_ro("num_connections", &mane::ESSubstratePhenotype::num_connections);

  m.def(
      "es_hyperneat_develop_genome",
      &mane::es_hyperneat_develop_genome,
      nb::arg("cppn"),
      nb::arg("input_coords"),
      nb::arg("output_coords"),
      nb::arg("config"),
      nb::arg("record_quadtree") = false);
  m.def(
      "es_hyperneat_develop_batch",
      &mane::es_hyperneat_develop_batch,
      nb::arg("cppns"),
      nb::arg("input_coords"),
      nb::arg("output_coords"),
      nb::arg("config"));
  m.def(
      "es_hyperneat_develop_state",
      [](const mane::NeatState& state,
         const mx::array& input_coords,
         const mx::array& output_coords,
         const mane::ESHyperNeatConfig& config) {
        return mane::es_hyperneat_develop_batch(state.population, input_coords, output_coords, config);
      },
      nb::arg("state"),
      nb::arg("input_coords"),
      nb::arg("output_coords"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // Standalone CPPN (2D Pattern Rendering & Spatial Coordinate Grids)
  // --------------------------------------------------------------------------
  m.def(
      "cppn_make_grid_2d",
      &mane::cppn_make_grid_2d,
      nb::arg("height"),
      nb::arg("width"),
      nb::arg("include_radius") = true,
      nb::arg("include_time") = false,
      nb::arg("scale") = 1.0f,
      nb::arg("center_x") = 0.0f,
      nb::arg("center_y") = 0.0f,
      nb::arg("time_val") = 0.0f);
  m.def(
      "cppn_render_2d",
      &mane::cppn_render_2d,
      nb::arg("batch"),
      nb::arg("height"),
      nb::arg("width"),
      nb::arg("include_radius") = true,
      nb::arg("include_time") = false,
      nb::arg("scale") = 1.0f,
      nb::arg("center_x") = 0.0f,
      nb::arg("center_y") = 0.0f,
      nb::arg("time_val") = 0.0f);

  // --------------------------------------------------------------------------
  // HyperNetworks, Dynamic HyperRNN & DCT Compressed Network Search
  // --------------------------------------------------------------------------
  nb::class_<mane::HyperNetConfig>(m, "HyperNetConfig")
      .def(nb::init<>())
      .def_rw("target_layer_sizes", &mane::HyperNetConfig::target_layer_sizes)
      .def_rw("embed_dim", &mane::HyperNetConfig::embed_dim)
      .def_rw("chunk_size", &mane::HyperNetConfig::chunk_size)
      .def_rw("hidden_dim", &mane::HyperNetConfig::hidden_dim)
      .def_rw("context_dim", &mane::HyperNetConfig::context_dim)
      .def_rw("output_scale", &mane::HyperNetConfig::output_scale);

  m.def("hypernet_num_chunks", &mane::hypernet_num_chunks, nb::arg("config"));
  m.def("hypernet_num_params", &mane::hypernet_num_params, nb::arg("config"));
  m.def(
      "hypernet_generate_weights",
      &mane::hypernet_generate_weights,
      nb::arg("hyper_params"),
      nb::arg("config"),
      nb::arg("context") = nb::none());

  nb::class_<mane::HyperRNNConfig>(m, "HyperRNNConfig")
      .def(nb::init<>())
      .def_rw("input_dim", &mane::HyperRNNConfig::input_dim)
      .def_rw("hidden_dim", &mane::HyperRNNConfig::hidden_dim)
      .def_rw("output_dim", &mane::HyperRNNConfig::output_dim)
      .def_rw("hyper_hidden_dim", &mane::HyperRNNConfig::hyper_hidden_dim)
      .def_rw("z_dim", &mane::HyperRNNConfig::z_dim);

  m.def("hyper_rnn_num_params", &mane::hyper_rnn_num_params, nb::arg("config"));
  m.def(
      "hyper_rnn_step",
      &mane::hyper_rnn_step,
      nb::arg("params"),
      nb::arg("x"),
      nb::arg("h_main"),
      nb::arg("h_hyper"),
      nb::arg("config"));
  m.def(
      "hyper_rnn_forward",
      &mane::hyper_rnn_forward,
      nb::arg("params"),
      nb::arg("x_seq"),
      nb::arg("config"));

  nb::class_<mane::DCTConfig>(m, "DCTConfig")
      .def(nb::init<>())
      .def_rw("target_layer_sizes", &mane::DCTConfig::target_layer_sizes)
      .def_rw("num_freqs", &mane::DCTConfig::num_freqs)
      .def_rw("compress_bias", &mane::DCTConfig::compress_bias)
      .def_rw("weight_scale", &mane::DCTConfig::weight_scale);

  m.def("dct_num_params", &mane::dct_num_params, nb::arg("config"));
  m.def("dct_decode_weights", &mane::dct_decode_weights, nb::arg("coeffs"), nb::arg("config"));

  // --------------------------------------------------------------------------
  // Robot Environments (MazeRobot, PlanarWalker, OctopusArm — Metal + CPU)
  // --------------------------------------------------------------------------
  nb::class_<mane::MazeSpec>(m, "MazeSpec")
      .def(
          nb::init<mx::array, float, float, float, float, float, float, float, float>(),
          nb::arg("walls"),
          nb::arg("start_x") = 0.12f,
          nb::arg("start_y") = 0.12f,
          nb::arg("start_heading") = 0.0f,
          nb::arg("goal_x") = 0.88f,
          nb::arg("goal_y") = 0.88f,
          nb::arg("goal_radius") = 0.065f,
          nb::arg("robot_radius") = 0.025f,
          nb::arg("sensor_range") = 0.55f)
      .def_rw("walls", &mane::MazeSpec::walls)
      .def_rw("start_x", &mane::MazeSpec::start_x)
      .def_rw("start_y", &mane::MazeSpec::start_y)
      .def_rw("start_heading", &mane::MazeSpec::start_heading)
      .def_rw("goal_x", &mane::MazeSpec::goal_x)
      .def_rw("goal_y", &mane::MazeSpec::goal_y)
      .def_rw("goal_radius", &mane::MazeSpec::goal_radius)
      .def_rw("robot_radius", &mane::MazeSpec::robot_radius)
      .def_rw("sensor_range", &mane::MazeSpec::sensor_range);

  nb::class_<mane::MazeTrajectory>(m, "MazeTrajectory")
      .def_ro("poses", &mane::MazeTrajectory::poses)
      .def_ro("rangefinders", &mane::MazeTrajectory::rangefinders)
      .def_ro("reached_goal", &mane::MazeTrajectory::reached_goal)
      .def_ro("goal_step", &mane::MazeTrajectory::goal_step)
      .def_ro("final_dist", &mane::MazeTrajectory::final_dist)
      .def_ro("fitness", &mane::MazeTrajectory::fitness);

  m.def("maze_preset", &mane::maze_preset, nb::arg("name"));
  m.def(
      "maze_robot_rollout_mlp",
      &mane::maze_robot_rollout_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("maze"),
      nb::arg("max_steps") = 400);
  m.def(
      "maze_robot_rollout_neat",
      &mane::maze_robot_rollout_neat,
      nb::arg("batch"),
      nb::arg("maze"),
      nb::arg("max_steps") = 400);
  m.def(
      "maze_robot_record_mlp",
      &mane::maze_robot_record_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("maze"),
      nb::arg("max_steps") = 400);
  m.def(
      "maze_robot_record_neat",
      &mane::maze_robot_record_neat,
      nb::arg("batch"),
      nb::arg("maze"),
      nb::arg("max_steps") = 400);

  nb::class_<mane::PlanarWalkerTrajectory>(m, "PlanarWalkerTrajectory")
      .def_ro("torso", &mane::PlanarWalkerTrajectory::torso)
      .def_ro("joints", &mane::PlanarWalkerTrajectory::joints)
      .def_ro("keypoints", &mane::PlanarWalkerTrajectory::keypoints)
      .def_ro("contacts", &mane::PlanarWalkerTrajectory::contacts)
      .def_ro("distance", &mane::PlanarWalkerTrajectory::distance)
      .def_ro("total_return", &mane::PlanarWalkerTrajectory::total_return)
      .def_ro("steps", &mane::PlanarWalkerTrajectory::steps)
      .def_ro("fell", &mane::PlanarWalkerTrajectory::fell);

  m.def(
      "planar_walker_rollout_mlp",
      &mane::planar_walker_rollout_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 2,
      nb::arg("max_steps") = 400);
  m.def(
      "planar_walker_rollout_neat",
      &mane::planar_walker_rollout_neat,
      nb::arg("batch"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 2,
      nb::arg("max_steps") = 400);
  m.def(
      "planar_walker_record_mlp",
      &mane::planar_walker_record_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("rng_key"),
      nb::arg("max_steps") = 400);
  m.def(
      "planar_walker_record_neat",
      &mane::planar_walker_record_neat,
      nb::arg("batch"),
      nb::arg("rng_key"),
      nb::arg("max_steps") = 400);

  nb::class_<mane::OctopusArmTrajectory>(m, "OctopusArmTrajectory")
      .def_ro("links", &mane::OctopusArmTrajectory::links)
      .def_ro("target", &mane::OctopusArmTrajectory::target)
      .def_ro("min_dist", &mane::OctopusArmTrajectory::min_dist)
      .def_ro("final_dist", &mane::OctopusArmTrajectory::final_dist)
      .def_ro("total_return", &mane::OctopusArmTrajectory::total_return);

  m.def(
      "octopus_arm_rollout_mlp",
      &mane::octopus_arm_rollout_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("rng_key"),
      nb::arg("num_segments") = 8,
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 200);
  m.def(
      "octopus_arm_rollout_neat",
      &mane::octopus_arm_rollout_neat,
      nb::arg("batch"),
      nb::arg("rng_key"),
      nb::arg("num_segments") = 8,
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 200);
  m.def(
      "octopus_arm_record_mlp",
      &mane::octopus_arm_record_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("rng_key"),
      nb::arg("num_segments") = 8,
      nb::arg("max_steps") = 200);
  m.def(
      "octopus_arm_record_neat",
      &mane::octopus_arm_record_neat,
      nb::arg("batch"),
      nb::arg("rng_key"),
      nb::arg("num_segments") = 8,
      nb::arg("max_steps") = 200);

  // --------------------------------------------------------------------------
  // Novelty Search & NSLC (Lehman & Stanley, 2008 / 2011; Conti et al., 2018)
  // --------------------------------------------------------------------------
  nb::class_<mane::NoveltyConfig>(m, "NoveltyConfig")
      .def(nb::init<>())
      .def_rw("descriptor_dim", &mane::NoveltyConfig::descriptor_dim)
      .def_rw("k", &mane::NoveltyConfig::k)
      .def_rw("threshold_init", &mane::NoveltyConfig::threshold_init)
      .def_rw("threshold_min", &mane::NoveltyConfig::threshold_min)
      .def_rw("threshold_max", &mane::NoveltyConfig::threshold_max)
      .def_rw("threshold_inc", &mane::NoveltyConfig::threshold_inc)
      .def_rw("threshold_dec", &mane::NoveltyConfig::threshold_dec)
      .def_rw("target_add_high", &mane::NoveltyConfig::target_add_high)
      .def_rw("adjust_gens", &mane::NoveltyConfig::adjust_gens)
      .def_rw("archive_add_prob", &mane::NoveltyConfig::archive_add_prob)
      .def_rw("max_archive_size", &mane::NoveltyConfig::max_archive_size)
      .def_rw("max_add_per_gen", &mane::NoveltyConfig::max_add_per_gen);

  nb::class_<mane::NoveltyState>(m, "NoveltyState")
      .def_ro("archive_descriptors", &mane::NoveltyState::archive_descriptors)
      .def_ro("archive_fitness", &mane::NoveltyState::archive_fitness)
      .def_ro("archive_size", &mane::NoveltyState::archive_size)
      .def_ro("threshold", &mane::NoveltyState::threshold)
      .def_ro("gens_since_add", &mane::NoveltyState::gens_since_add)
      .def_ro("total_added", &mane::NoveltyState::total_added)
      .def_ro("generation", &mane::NoveltyState::generation);

  m.def("novelty_init", &mane::novelty_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def(
      "novelty_score",
      &mane::novelty_score,
      nb::arg("state"),
      nb::arg("descriptors"),
      nb::arg("config"),
      nb::arg("fitness") = nb::none());
  m.def(
      "novelty_update",
      &mane::novelty_update,
      nb::arg("state"),
      nb::arg("descriptors"),
      nb::arg("config"),
      nb::arg("fitness") = nb::none());
  m.def(
      "novelty_update_inplace",
      &mane::novelty_update_inplace,
      nb::arg("state"),
      nb::arg("descriptors"),
      nb::arg("config"),
      nb::arg("fitness") = nb::none());
}
