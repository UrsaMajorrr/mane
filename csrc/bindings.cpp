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
#include "mane/map_elites.hpp"
#include "mane/qd_emitters.hpp"
#include "mane/dip.hpp"
#include "mane/codeepneat.hpp"
#include "mane/rtneat.hpp"
#include "mane/cppn3d.hpp"
#include "mane/nca.hpp"
#include "mane/ndp.hpp"
#include "mane/poet.hpp"
#include "mane/enas.hpp"
#include "mane/metalearn.hpp"
#include "mane/es_maml.hpp"
#include "mane/adaptive_ntm.hpp"
#include "mane/genai.hpp"
#include "mane/robots.hpp"
#include "mane/sodarace.hpp"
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
  m.def(
      "nsga2_rank_and_crowding",
      &mane::nsga2_rank_and_crowding,
      nb::arg("obj1"),
      nb::arg("obj2"));

  // Standalone Quality-Diversity NSLC (Lehman & Stanley, 2011 GECCO)
  nb::class_<mane::NslcConfig>(m, "NslcConfig")
      .def(nb::init<>())
      .def_rw("num_dims", &mane::NslcConfig::num_dims)
      .def_rw("descriptor_dim", &mane::NslcConfig::descriptor_dim)
      .def_rw("popsize", &mane::NslcConfig::popsize)
      .def_rw("k", &mane::NslcConfig::k)
      .def_rw("init_mean", &mane::NslcConfig::init_mean)
      .def_rw("init_sigma", &mane::NslcConfig::init_sigma)
      .def_rw("iso_sigma", &mane::NslcConfig::iso_sigma)
      .def_rw("line_sigma", &mane::NslcConfig::line_sigma)
      .def_rw("archive_sample_rate", &mane::NslcConfig::archive_sample_rate)
      .def_rw("min_bound", &mane::NslcConfig::min_bound)
      .def_rw("max_bound", &mane::NslcConfig::max_bound)
      .def_rw("threshold_init", &mane::NslcConfig::threshold_init)
      .def_rw("threshold_min", &mane::NslcConfig::threshold_min)
      .def_rw("threshold_max", &mane::NslcConfig::threshold_max)
      .def_rw("threshold_inc", &mane::NslcConfig::threshold_inc)
      .def_rw("threshold_dec", &mane::NslcConfig::threshold_dec)
      .def_rw("target_add_high", &mane::NslcConfig::target_add_high)
      .def_rw("adjust_gens", &mane::NslcConfig::adjust_gens)
      .def_rw("local_radius", &mane::NslcConfig::local_radius)
      .def_rw("local_radius_ratio", &mane::NslcConfig::local_radius_ratio)
      .def_rw("max_archive_size", &mane::NslcConfig::max_archive_size)
      .def_rw("max_add_per_gen", &mane::NslcConfig::max_add_per_gen);

  nb::class_<mane::NslcState>(m, "NslcState")
      .def_ro("pop_params", &mane::NslcState::pop_params)
      .def_ro("pop_descriptors", &mane::NslcState::pop_descriptors)
      .def_ro("pop_fitness", &mane::NslcState::pop_fitness)
      .def_ro("pop_novelty", &mane::NslcState::pop_novelty)
      .def_ro("pop_local_comp", &mane::NslcState::pop_local_comp)
      .def_ro("pop_rank", &mane::NslcState::pop_rank)
      .def_ro("pop_crowding", &mane::NslcState::pop_crowding)
      .def_ro("archive_params", &mane::NslcState::archive_params)
      .def_ro("archive_descriptors", &mane::NslcState::archive_descriptors)
      .def_ro("archive_fitness", &mane::NslcState::archive_fitness)
      .def_ro("best_params", &mane::NslcState::best_params)
      .def_ro("best_descriptor", &mane::NslcState::best_descriptor)
      .def_ro("best_fitness", &mane::NslcState::best_fitness)
      .def_ro("archive_size", &mane::NslcState::archive_size)
      .def_ro("threshold", &mane::NslcState::threshold)
      .def_ro("gens_since_add", &mane::NslcState::gens_since_add)
      .def_ro("total_added", &mane::NslcState::total_added)
      .def_ro("total_replaced", &mane::NslcState::total_replaced)
      .def_ro("pareto_front_size", &mane::NslcState::pareto_front_size)
      .def_ro("generation", &mane::NslcState::generation)
      .def_ro("initialized", &mane::NslcState::initialized);

  m.def("nslc_init", &mane::nslc_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("nslc_ask", &mane::nslc_ask, nb::arg("state"), nb::arg("config"));
  m.def(
      "nslc_tell",
      &mane::nslc_tell,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("descriptors"),
      nb::arg("fitness"),
      nb::arg("config"));
  m.def(
      "nslc_tell_inplace",
      &mane::nslc_tell_inplace,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("descriptors"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // MAP-Elites & CVT-MAP-Elites (Mouret & Clune, 2015; Vassiliades et al., 2018)
  // --------------------------------------------------------------------------
  nb::enum_<mane::MapElitesMode>(m, "MapElitesMode")
      .value("Grid", mane::MapElitesMode::Grid)
      .value("CVT", mane::MapElitesMode::CVT);

  nb::class_<mane::MapElitesConfig>(m, "MapElitesConfig")
      .def(nb::init<>())
      .def_rw("num_dims", &mane::MapElitesConfig::num_dims)
      .def_rw("descriptor_dim", &mane::MapElitesConfig::descriptor_dim)
      .def_rw("batch_size", &mane::MapElitesConfig::batch_size)
      .def_rw("mode", &mane::MapElitesConfig::mode)
      .def_rw("grid_shape", &mane::MapElitesConfig::grid_shape)
      .def_rw("num_centroids", &mane::MapElitesConfig::num_centroids)
      .def_rw("cvt_samples", &mane::MapElitesConfig::cvt_samples)
      .def_rw("cvt_iters", &mane::MapElitesConfig::cvt_iters)
      .def_rw("bd_min", &mane::MapElitesConfig::bd_min)
      .def_rw("bd_max", &mane::MapElitesConfig::bd_max)
      .def_rw("init_batches", &mane::MapElitesConfig::init_batches)
      .def_rw("init_mean", &mane::MapElitesConfig::init_mean)
      .def_rw("init_sigma", &mane::MapElitesConfig::init_sigma)
      .def_rw("iso_sigma", &mane::MapElitesConfig::iso_sigma)
      .def_rw("line_sigma", &mane::MapElitesConfig::line_sigma)
      .def_rw("min_bound", &mane::MapElitesConfig::min_bound)
      .def_rw("max_bound", &mane::MapElitesConfig::max_bound)
      .def_rw("use_curiosity", &mane::MapElitesConfig::use_curiosity)
      .def_rw("qd_score_offset", &mane::MapElitesConfig::qd_score_offset)
      .def_rw("archive_lr", &mane::MapElitesConfig::archive_lr)
      .def_rw("threshold_min", &mane::MapElitesConfig::threshold_min);

  nb::class_<mane::MapElitesState>(m, "MapElitesState")
      .def_ro("elite_params", &mane::MapElitesState::elite_params)
      .def_ro("elite_descriptors", &mane::MapElitesState::elite_descriptors)
      .def_ro("elite_fitness", &mane::MapElitesState::elite_fitness)
      .def_ro("occupied", &mane::MapElitesState::occupied)
      .def_ro("curiosity", &mane::MapElitesState::curiosity)
      .def_ro("centroids", &mane::MapElitesState::centroids)
      .def_ro("thresholds", &mane::MapElitesState::thresholds)
      .def_ro("best_params", &mane::MapElitesState::best_params)
      .def_ro("best_descriptor", &mane::MapElitesState::best_descriptor)
      .def_ro("best_fitness", &mane::MapElitesState::best_fitness)
      .def_ro("num_cells", &mane::MapElitesState::num_cells)
      .def_ro("num_filled", &mane::MapElitesState::num_filled)
      .def_ro("coverage", &mane::MapElitesState::coverage)
      .def_ro("qd_score", &mane::MapElitesState::qd_score)
      .def_ro("total_added", &mane::MapElitesState::total_added)
      .def_ro("total_improved", &mane::MapElitesState::total_improved)
      .def_ro("generation", &mane::MapElitesState::generation);

  m.def("map_elites_init", &mane::map_elites_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def(
      "map_elites_assign_cells",
      &mane::map_elites_assign_cells,
      nb::arg("descriptors"),
      nb::arg("state"),
      nb::arg("config"));
  m.def("map_elites_ask", &mane::map_elites_ask, nb::arg("state"), nb::arg("config"));
  m.def(
      "map_elites_tell",
      &mane::map_elites_tell,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("descriptors"),
      nb::arg("fitness"),
      nb::arg("config"));
  m.def(
      "map_elites_tell_inplace",
      &mane::map_elites_tell_inplace,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("descriptors"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // ME-ES (2020), CMA-ME (2020), CMA-MAE (2023), CMA-MEGA / CMA-MAEGA (2021/2023)
  // --------------------------------------------------------------------------
  nb::enum_<mane::MeesEmitterType>(m, "MeesEmitterType")
      .value("Fitness", mane::MeesEmitterType::Fitness)
      .value("Explore", mane::MeesEmitterType::Explore);

  nb::class_<mane::MeesConfig>(m, "MeesConfig")
      .def(nb::init<>())
      .def_rw("archive", &mane::MeesConfig::archive)
      .def_rw("novelty", &mane::MeesConfig::novelty)
      .def_rw("emitter_types", &mane::MeesConfig::emitter_types)
      .def_rw("batch_size", &mane::MeesConfig::batch_size)
      .def_rw("sigma", &mane::MeesConfig::sigma)
      .def_rw("lr", &mane::MeesConfig::lr)
      .def_rw("adam_beta1", &mane::MeesConfig::adam_beta1)
      .def_rw("adam_beta2", &mane::MeesConfig::adam_beta2)
      .def_rw("adam_eps", &mane::MeesConfig::adam_eps)
      .def_rw("steps_per_restart", &mane::MeesConfig::steps_per_restart)
      .def_rw("antithetic", &mane::MeesConfig::antithetic);

  nb::class_<mane::MeesState>(m, "MeesState")
      .def_ro("archive", &mane::MeesState::archive)
      .def_ro("novelty", &mane::MeesState::novelty)
      .def_ro("total_restarts", &mane::MeesState::total_restarts)
      .def_ro("generation", &mane::MeesState::generation);

  m.def("mees_init", &mane::mees_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("mees_ask", &mane::mees_ask, nb::arg("state"), nb::arg("config"));
  m.def(
      "mees_tell_inplace",
      &mane::mees_tell_inplace,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("descriptors"),
      nb::arg("fitness"),
      nb::arg("config"));

  nb::enum_<mane::CmaEmitterType>(m, "CmaEmitterType")
      .value("Improvement", mane::CmaEmitterType::Improvement)
      .value("Optimizing", mane::CmaEmitterType::Optimizing)
      .value("RandomDirection", mane::CmaEmitterType::RandomDirection);

  nb::class_<mane::CmaQdConfig>(m, "CmaQdConfig")
      .def(nb::init<>())
      .def_rw("archive", &mane::CmaQdConfig::archive)
      .def_rw("emitter_types", &mane::CmaQdConfig::emitter_types)
      .def_rw("batch_size", &mane::CmaQdConfig::batch_size)
      .def_rw("sigma0", &mane::CmaQdConfig::sigma0)
      .def_rw("sigma_min", &mane::CmaQdConfig::sigma_min)
      .def_rw("sigma_max", &mane::CmaQdConfig::sigma_max)
      .def_rw("eig_eps", &mane::CmaQdConfig::eig_eps)
      .def_rw("eig_interval", &mane::CmaQdConfig::eig_interval)
      .def_rw("restart_on_empty", &mane::CmaQdConfig::restart_on_empty)
      .def_rw("tol_fun", &mane::CmaQdConfig::tol_fun)
      .def_rw("stagnation_steps", &mane::CmaQdConfig::stagnation_steps);

  nb::class_<mane::CmaQdState>(m, "CmaQdState")
      .def_ro("archive", &mane::CmaQdState::archive)
      .def_ro("total_restarts", &mane::CmaQdState::total_restarts)
      .def_ro("generation", &mane::CmaQdState::generation);

  m.def("cma_qd_init", &mane::cma_qd_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("cma_qd_ask", &mane::cma_qd_ask, nb::arg("state"), nb::arg("config"));
  m.def(
      "cma_qd_tell_inplace",
      &mane::cma_qd_tell_inplace,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("descriptors"),
      nb::arg("fitness"),
      nb::arg("config"));

  nb::class_<mane::CmaMegaConfig>(m, "CmaMegaConfig")
      .def(nb::init<>())
      .def_rw("archive", &mane::CmaMegaConfig::archive)
      .def_rw("num_emitters", &mane::CmaMegaConfig::num_emitters)
      .def_rw("batch_size", &mane::CmaMegaConfig::batch_size)
      .def_rw("sigma_g", &mane::CmaMegaConfig::sigma_g)
      .def_rw("lr", &mane::CmaMegaConfig::lr)
      .def_rw("adam_beta1", &mane::CmaMegaConfig::adam_beta1)
      .def_rw("adam_beta2", &mane::CmaMegaConfig::adam_beta2)
      .def_rw("adam_eps", &mane::CmaMegaConfig::adam_eps)
      .def_rw("grad_eps", &mane::CmaMegaConfig::grad_eps)
      .def_rw("normalize_grads", &mane::CmaMegaConfig::normalize_grads)
      .def_rw("sigma_min", &mane::CmaMegaConfig::sigma_min)
      .def_rw("sigma_max", &mane::CmaMegaConfig::sigma_max);

  nb::class_<mane::CmaMegaState>(m, "CmaMegaState")
      .def_ro("archive", &mane::CmaMegaState::archive)
      .def_ro("total_restarts", &mane::CmaMegaState::total_restarts)
      .def_ro("generation", &mane::CmaMegaState::generation);

  m.def("cma_mega_init", &mane::cma_mega_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("cma_mega_solution_points", &mane::cma_mega_solution_points, nb::arg("state"));
  m.def(
      "cma_mega_ask",
      &mane::cma_mega_ask,
      nb::arg("state"),
      nb::arg("grad_f"),
      nb::arg("jac_bd"),
      nb::arg("config"));
  m.def(
      "cma_mega_tell_inplace",
      &mane::cma_mega_tell_inplace,
      nb::arg("state"),
      nb::arg("branches"),
      nb::arg("descriptors"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // Deep Innovation Protection (DIP) — Risi & Stanley (2021, AAAI)
  // --------------------------------------------------------------------------
  m.def(
      "nsga2_rank_and_crowding_nd",
      &mane::nsga2_rank_and_crowding_nd,
      nb::arg("objectives"));

  nb::class_<mane::DipConfig>(m, "DipConfig")
      .def(nb::init<>())
      .def_rw("module_dims", &mane::DipConfig::module_dims)
      .def_rw("protected_modules", &mane::DipConfig::protected_modules)
      .def_rw("module_mutate_probs", &mane::DipConfig::module_mutate_probs)
      .def_rw("module_mutate_sigmas", &mane::DipConfig::module_mutate_sigmas)
      .def_rw("popsize", &mane::DipConfig::popsize)
      .def_rw("offspring_size", &mane::DipConfig::offspring_size)
      .def_rw("init_sigma", &mane::DipConfig::init_sigma)
      .def_rw("crossover_rate", &mane::DipConfig::crossover_rate)
      .def_rw("age_cap", &mane::DipConfig::age_cap)
      .def_rw("always_mutate_downstream", &mane::DipConfig::always_mutate_downstream)
      .def_rw("min_bound", &mane::DipConfig::min_bound)
      .def_rw("max_bound", &mane::DipConfig::max_bound);

  nb::class_<mane::DipState>(m, "DipState")
      .def_ro("pop_params", &mane::DipState::pop_params)
      .def_ro("pop_fitness", &mane::DipState::pop_fitness)
      .def_ro("pop_ages", &mane::DipState::pop_ages)
      .def_ro("pop_rank", &mane::DipState::pop_rank)
      .def_ro("pop_crowding", &mane::DipState::pop_crowding)
      .def_ro("best_params", &mane::DipState::best_params)
      .def_ro("best_ages", &mane::DipState::best_ages)
      .def_ro("best_fitness", &mane::DipState::best_fitness)
      .def_ro("num_dims", &mane::DipState::num_dims)
      .def_ro("pareto_front_size", &mane::DipState::pareto_front_size)
      .def_ro("total_upstream_innovations", &mane::DipState::total_upstream_innovations)
      .def_ro("generation", &mane::DipState::generation)
      .def_ro("initialized", &mane::DipState::initialized);

  m.def("dip_init", &mane::dip_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("dip_ask", &mane::dip_ask, nb::arg("state"), nb::arg("config"));
  m.def(
      "dip_tell",
      &mane::dip_tell,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("fitness"),
      nb::arg("config"));
  m.def(
      "dip_tell_inplace",
      &mane::dip_tell_inplace,
      nb::arg("state"),
      nb::arg("solutions"),
      nb::arg("fitness"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // CoDeepNEAT — Miikkulainen et al. (2019, Evolving Deep Neural Networks)
  // --------------------------------------------------------------------------
  nb::enum_<mane::CdnLayerType>(m, "CdnLayerType")
      .value("Linear", mane::CdnLayerType::Linear)
      .value("Conv2d", mane::CdnLayerType::Conv2d)
      .value("DepthwiseSep", mane::CdnLayerType::DepthwiseSep)
      .value("Residual", mane::CdnLayerType::Residual);

  nb::enum_<mane::CdnActivation>(m, "CdnActivation")
      .value("ReLU", mane::CdnActivation::ReLU)
      .value("GELU", mane::CdnActivation::GELU)
      .value("SiLU", mane::CdnActivation::SiLU)
      .value("Tanh", mane::CdnActivation::Tanh);

  nb::class_<mane::CdnLayerNode>(m, "CdnLayerNode")
      .def_ro("id", &mane::CdnLayerNode::id)
      .def_ro("is_input", &mane::CdnLayerNode::is_input)
      .def_ro("is_output", &mane::CdnLayerNode::is_output)
      .def_ro("layer_type", &mane::CdnLayerNode::layer_type)
      .def_ro("width", &mane::CdnLayerNode::width)
      .def_ro("kernel_size", &mane::CdnLayerNode::kernel_size)
      .def_ro("activation", &mane::CdnLayerNode::activation)
      .def_ro("use_norm", &mane::CdnLayerNode::use_norm)
      .def_ro("dropout", &mane::CdnLayerNode::dropout);

  nb::class_<mane::CdnEdge>(m, "CdnEdge")
      .def_ro("in_node", &mane::CdnEdge::in_node)
      .def_ro("out_node", &mane::CdnEdge::out_node)
      .def_ro("innovation", &mane::CdnEdge::innovation)
      .def_ro("enabled", &mane::CdnEdge::enabled);

  nb::class_<mane::CdnModuleGenome>(m, "CdnModuleGenome")
      .def_ro("id", &mane::CdnModuleGenome::id)
      .def_ro("species_id", &mane::CdnModuleGenome::species_id)
      .def_ro("nodes", &mane::CdnModuleGenome::nodes)
      .def_ro("edges", &mane::CdnModuleGenome::edges)
      .def_ro("fitness", &mane::CdnModuleGenome::fitness)
      .def_ro("eval_count", &mane::CdnModuleGenome::eval_count);

  nb::class_<mane::CdnBlueprintNode>(m, "CdnBlueprintNode")
      .def_ro("id", &mane::CdnBlueprintNode::id)
      .def_ro("is_input", &mane::CdnBlueprintNode::is_input)
      .def_ro("is_output", &mane::CdnBlueprintNode::is_output)
      .def_ro("module_species_id", &mane::CdnBlueprintNode::module_species_id);

  nb::class_<mane::CdnBlueprintGenome>(m, "CdnBlueprintGenome")
      .def_ro("id", &mane::CdnBlueprintGenome::id)
      .def_ro("species_id", &mane::CdnBlueprintGenome::species_id)
      .def_ro("nodes", &mane::CdnBlueprintGenome::nodes)
      .def_ro("edges", &mane::CdnBlueprintGenome::edges)
      .def_ro("learning_rate", &mane::CdnBlueprintGenome::learning_rate)
      .def_ro("weight_decay", &mane::CdnBlueprintGenome::weight_decay)
      .def_ro("fitness", &mane::CdnBlueprintGenome::fitness);

  nb::class_<mane::CdnAssembledLayer>(m, "CdnAssembledLayer")
      .def_ro("id", &mane::CdnAssembledLayer::id)
      .def_ro("is_input", &mane::CdnAssembledLayer::is_input)
      .def_ro("is_output", &mane::CdnAssembledLayer::is_output)
      .def_ro("layer_type", &mane::CdnAssembledLayer::layer_type)
      .def_ro("width", &mane::CdnAssembledLayer::width)
      .def_ro("kernel_size", &mane::CdnAssembledLayer::kernel_size)
      .def_ro("activation", &mane::CdnAssembledLayer::activation)
      .def_ro("use_norm", &mane::CdnAssembledLayer::use_norm)
      .def_ro("dropout", &mane::CdnAssembledLayer::dropout)
      .def_ro("source_blueprint_node", &mane::CdnAssembledLayer::source_blueprint_node)
      .def_ro("source_module_id", &mane::CdnAssembledLayer::source_module_id)
      .def_ro("source_module_species", &mane::CdnAssembledLayer::source_module_species);

  nb::class_<mane::CdnAssembledNetwork>(m, "CdnAssembledNetwork")
      .def_ro("blueprint_idx", &mane::CdnAssembledNetwork::blueprint_idx)
      .def_ro("blueprint_id", &mane::CdnAssembledNetwork::blueprint_id)
      .def_ro("blueprint_species", &mane::CdnAssembledNetwork::blueprint_species)
      .def_ro("module_indices", &mane::CdnAssembledNetwork::module_indices)
      .def_ro("layers", &mane::CdnAssembledNetwork::layers)
      .def_ro("edges", &mane::CdnAssembledNetwork::edges)
      .def_ro("learning_rate", &mane::CdnAssembledNetwork::learning_rate)
      .def_ro("weight_decay", &mane::CdnAssembledNetwork::weight_decay)
      .def_ro("num_modules", &mane::CdnAssembledNetwork::num_modules)
      .def_ro("depth", &mane::CdnAssembledNetwork::depth);

  nb::class_<mane::CdnConfig>(m, "CdnConfig")
      .def(nb::init<>())
      .def_rw("module_popsize", &mane::CdnConfig::module_popsize)
      .def_rw("blueprint_popsize", &mane::CdnConfig::blueprint_popsize)
      .def_rw("assemblies_per_gen", &mane::CdnConfig::assemblies_per_gen)
      .def_rw("target_module_species", &mane::CdnConfig::target_module_species)
      .def_rw("target_blueprint_species", &mane::CdnConfig::target_blueprint_species)
      .def_rw("spatial_mode", &mane::CdnConfig::spatial_mode)
      .def_rw("width_choices", &mane::CdnConfig::width_choices)
      .def_rw("kernel_choices", &mane::CdnConfig::kernel_choices)
      .def_rw("max_dropout", &mane::CdnConfig::max_dropout)
      .def_rw("mod_add_node_rate", &mane::CdnConfig::mod_add_node_rate)
      .def_rw("mod_add_edge_rate", &mane::CdnConfig::mod_add_edge_rate)
      .def_rw("mod_mutate_param_rate", &mane::CdnConfig::mod_mutate_param_rate)
      .def_rw("mod_max_hidden_layers", &mane::CdnConfig::mod_max_hidden_layers)
      .def_rw("bp_add_node_rate", &mane::CdnConfig::bp_add_node_rate)
      .def_rw("bp_add_edge_rate", &mane::CdnConfig::bp_add_edge_rate)
      .def_rw("bp_mutate_ptr_rate", &mane::CdnConfig::bp_mutate_ptr_rate)
      .def_rw("bp_mutate_lr_rate", &mane::CdnConfig::bp_mutate_lr_rate)
      .def_rw("bp_max_modules", &mane::CdnConfig::bp_max_modules)
      .def_rw("lr_min", &mane::CdnConfig::lr_min)
      .def_rw("lr_max", &mane::CdnConfig::lr_max)
      .def_rw("wd_min", &mane::CdnConfig::wd_min)
      .def_rw("wd_max", &mane::CdnConfig::wd_max)
      .def_rw("crossover_rate", &mane::CdnConfig::crossover_rate)
      .def_rw("survival_rate", &mane::CdnConfig::survival_rate)
      .def_rw("elitism", &mane::CdnConfig::elitism);

  nb::class_<mane::CdnState>(m, "CdnState")
      .def_ro("modules", &mane::CdnState::modules)
      .def_ro("blueprints", &mane::CdnState::blueprints)
      .def_ro("best_network", &mane::CdnState::best_network)
      .def_ro("best_fitness", &mane::CdnState::best_fitness)
      .def_ro("has_best", &mane::CdnState::has_best)
      .def_ro("num_module_species", &mane::CdnState::num_module_species)
      .def_ro("num_blueprint_species", &mane::CdnState::num_blueprint_species)
      .def_ro("generation", &mane::CdnState::generation);

  m.def("codeepneat_init", &mane::codeepneat_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("codeepneat_ask", &mane::codeepneat_ask, nb::arg("state"), nb::arg("config"));
  m.def(
      "codeepneat_tell_inplace",
      &mane::codeepneat_tell_inplace,
      nb::arg("state"),
      nb::arg("fitnesses"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // rtNEAT (Stanley, Bryant & Miikkulainen, 2005 — NERO Real-Time Evolution)
  // --------------------------------------------------------------------------
  m.def(
      "neat_breed_one",
      &mane::neat_breed_one,
      nb::arg("parent1"),
      nb::arg("fit1"),
      nb::arg("parent2"),
      nb::arg("fit2"),
      nb::arg("state"),
      nb::arg("config"),
      nb::arg("allow_crossover") = true);

  nb::class_<mane::RtNeatConfig>(m, "RtNeatConfig")
      .def(nb::init<>())
      .def_rw("neat", &mane::RtNeatConfig::neat)
      .def_rw("min_lifetime", &mane::RtNeatConfig::min_lifetime)
      .def_rw("replacement_interval", &mane::RtNeatConfig::replacement_interval)
      .def_rw("fitness_ema_alpha", &mane::RtNeatConfig::fitness_ema_alpha);

  nb::class_<mane::RtNeatState>(m, "RtNeatState")
      .def_ro("neat", &mane::RtNeatState::neat)
      .def_ro("compiled_batch", &mane::RtNeatState::compiled_batch)
      .def_ro("ages", &mane::RtNeatState::ages)
      .def_ro("live_fitness", &mane::RtNeatState::live_fitness)
      .def_ro("cumulative_reward", &mane::RtNeatState::cumulative_reward)
      .def_ro("total_ticks", &mane::RtNeatState::total_ticks)
      .def_ro("total_replacements", &mane::RtNeatState::total_replacements)
      .def_ro("ticks_since_replace", &mane::RtNeatState::ticks_since_replace)
      .def_ro("last_replaced_slot", &mane::RtNeatState::last_replaced_slot);

  m.def("rtneat_init", &mane::rtneat_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("rtneat_act", &mane::rtneat_act, nb::arg("state"), nb::arg("obs"));
  m.def(
      "rtneat_step_inplace",
      &mane::rtneat_step_inplace,
      nb::arg("state"),
      nb::arg("step_rewards"),
      nb::arg("config"));

  // --------------------------------------------------------------------------
  // 3D CPPN Volumetric Renderer & Watertight Mesh Extractor (EndlessForms)
  // --------------------------------------------------------------------------
  nb::class_<mane::Mesh3D>(m, "Mesh3D")
      .def_ro("vertices", &mane::Mesh3D::vertices)
      .def_ro("normals", &mane::Mesh3D::normals)
      .def_ro("colors", &mane::Mesh3D::colors)
      .def_ro("faces", &mane::Mesh3D::faces)
      .def_ro("num_vertices", &mane::Mesh3D::num_vertices)
      .def_ro("num_faces", &mane::Mesh3D::num_faces)
      .def_ro("fill_ratio", &mane::Mesh3D::fill_ratio);

  m.def(
      "cppn_render_3d",
      &mane::cppn_render_3d,
      nb::arg("batch"),
      nb::arg("depth"),
      nb::arg("height"),
      nb::arg("width"),
      nb::arg("include_radius") = true,
      nb::arg("mirror_x") = true,
      nb::arg("scale") = 1.0f);
  m.def(
      "cppn_extract_mesh",
      &mane::cppn_extract_mesh,
      nb::arg("volume"),
      nb::arg("iso_level") = 0.0f,
      nb::arg("scale") = 1.0f);
  m.def("export_mesh_obj", &mane::export_mesh_obj, nb::arg("mesh"), nb::arg("path"));
  m.def("export_mesh_stl", &mane::export_mesh_stl, nb::arg("mesh"), nb::arg("path"));

  // --------------------------------------------------------------------------
  // NCA, CA-NEAT & HyperNCA (Mordvintsev et al. 2020; Najarro et al. 2022)
  // --------------------------------------------------------------------------
  nb::class_<mane::NcaConfig>(m, "NcaConfig")
      .def(nb::init<>())
      .def_rw("channels", &mane::NcaConfig::channels)
      .def_rw("hidden_dim", &mane::NcaConfig::hidden_dim)
      .def_rw("fire_rate", &mane::NcaConfig::fire_rate)
      .def_rw("alive_threshold", &mane::NcaConfig::alive_threshold)
      .def_rw("alpha_channel", &mane::NcaConfig::alpha_channel)
      .def_rw("step_size", &mane::NcaConfig::step_size)
      .def_rw("use_laplacian", &mane::NcaConfig::use_laplacian)
      .def_rw("wrap_boundary", &mane::NcaConfig::wrap_boundary)
      .def_rw("state_clamp", &mane::NcaConfig::state_clamp);

  m.def("nca_perception_dim", &mane::nca_perception_dim, nb::arg("config"));
  m.def("nca_num_params", &mane::nca_num_params, nb::arg("config"));
  m.def(
      "nca_seed_grid",
      &mane::nca_seed_grid,
      nb::arg("batch_size"),
      nb::arg("height"),
      nb::arg("width"),
      nb::arg("channels"),
      nb::arg("alpha_channel") = 3);
  m.def(
      "nca_apply_damage",
      &mane::nca_apply_damage,
      nb::arg("grid"),
      nb::arg("cx"),
      nb::arg("cy"),
      nb::arg("radius"));
  m.def(
      "nca_perceive",
      &mane::nca_perceive,
      nb::arg("grid"),
      nb::arg("use_laplacian") = false,
      nb::arg("wrap_boundary") = false);
  m.def(
      "nca_step",
      &mane::nca_step,
      nb::arg("grid"),
      nb::arg("params"),
      nb::arg("config"),
      nb::arg("rng_key"));
  m.def(
      "nca_rollout",
      &mane::nca_rollout,
      nb::arg("grid"),
      nb::arg("params"),
      nb::arg("steps"),
      nb::arg("config"),
      nb::arg("rng_key"));

  nb::class_<mane::CaNeatConfig>(m, "CaNeatConfig")
      .def(nb::init<>())
      .def_rw("channels", &mane::CaNeatConfig::channels)
      .def_rw("use_sobel", &mane::CaNeatConfig::use_sobel)
      .def_rw("fire_rate", &mane::CaNeatConfig::fire_rate)
      .def_rw("alive_threshold", &mane::CaNeatConfig::alive_threshold)
      .def_rw("alpha_channel", &mane::CaNeatConfig::alpha_channel)
      .def_rw("step_size", &mane::CaNeatConfig::step_size)
      .def_rw("wrap_boundary", &mane::CaNeatConfig::wrap_boundary)
      .def_rw("state_clamp", &mane::CaNeatConfig::state_clamp);

  m.def("ca_neat_input_dim", &mane::ca_neat_input_dim, nb::arg("config"));
  m.def(
      "ca_neat_step",
      &mane::ca_neat_step,
      nb::arg("grid"),
      nb::arg("batch"),
      nb::arg("config"),
      nb::arg("rng_key"));
  m.def(
      "ca_neat_rollout",
      &mane::ca_neat_rollout,
      nb::arg("grid"),
      nb::arg("batch"),
      nb::arg("steps"),
      nb::arg("config"),
      nb::arg("rng_key"));

  nb::class_<mane::HyperNcaConfig>(m, "HyperNcaConfig")
      .def(nb::init<>())
      .def_rw("nca", &mane::HyperNcaConfig::nca)
      .def_rw("target_layer_sizes", &mane::HyperNcaConfig::target_layer_sizes)
      .def_rw("grid_height", &mane::HyperNcaConfig::grid_height)
      .def_rw("grid_width", &mane::HyperNcaConfig::grid_width)
      .def_rw("dev_steps", &mane::HyperNcaConfig::dev_steps)
      .def_rw("weight_scale", &mane::HyperNcaConfig::weight_scale)
      .def_rw("coordinate_seed", &mane::HyperNcaConfig::coordinate_seed);

  m.def("hypernca_num_params", &mane::hypernca_num_params, nb::arg("config"));
  m.def(
      "hypernca_decode",
      &mane::hypernca_decode,
      nb::arg("hyper_params"),
      nb::arg("config"),
      nb::arg("rng_key"));
  m.def(
      "hypernca_develop_and_decode",
      &mane::hypernca_develop_and_decode,
      nb::arg("hyper_params"),
      nb::arg("config"),
      nb::arg("rng_key"));

  // --------------------------------------------------------------------------
  // GCA, NDP & Lifelong NDP (Grattarola et al. 2021; Najarro et al. 2023)
  // --------------------------------------------------------------------------
  nb::class_<mane::GcaConfig>(m, "GcaConfig")
      .def(nb::init<>())
      .def_rw("node_dim", &mane::GcaConfig::node_dim)
      .def_rw("hidden_dim", &mane::GcaConfig::hidden_dim)
      .def_rw("agg_mode", &mane::GcaConfig::agg_mode)
      .def_rw("fire_rate", &mane::GcaConfig::fire_rate)
      .def_rw("step_size", &mane::GcaConfig::step_size)
      .def_rw("state_clamp", &mane::GcaConfig::state_clamp);

  m.def("gca_num_params", &mane::gca_num_params, nb::arg("config"));
  m.def(
      "gca_step",
      &mane::gca_step,
      nb::arg("node_states"),
      nb::arg("adj"),
      nb::arg("params"),
      nb::arg("config"),
      nb::arg("rng_key"));
  m.def(
      "gca_rollout",
      &mane::gca_rollout,
      nb::arg("node_states"),
      nb::arg("adj"),
      nb::arg("params"),
      nb::arg("steps"),
      nb::arg("config"),
      nb::arg("rng_key"));

  nb::class_<mane::NdpConfig>(m, "NdpConfig")
      .def(nb::init<>())
      .def_rw("num_inputs", &mane::NdpConfig::num_inputs)
      .def_rw("num_outputs", &mane::NdpConfig::num_outputs)
      .def_rw("init_nodes", &mane::NdpConfig::init_nodes)
      .def_rw("max_nodes", &mane::NdpConfig::max_nodes)
      .def_rw("node_dim", &mane::NdpConfig::node_dim)
      .def_rw("hidden_dim", &mane::NdpConfig::hidden_dim)
      .def_rw("dev_steps", &mane::NdpConfig::dev_steps)
      .def_rw("mitosis_threshold", &mane::NdpConfig::mitosis_threshold)
      .def_rw("max_divisions_per_step", &mane::NdpConfig::max_divisions_per_step)
      .def_rw("edge_threshold", &mane::NdpConfig::edge_threshold)
      .def_rw("weight_scale", &mane::NdpConfig::weight_scale)
      .def_rw("recurrent_steps", &mane::NdpConfig::recurrent_steps)
      .def_rw("step_size", &mane::NdpConfig::step_size);

  nb::class_<mane::NdpGrownGraph>(m, "NdpGrownGraph")
      .def_ro("weights", &mane::NdpGrownGraph::weights)
      .def_ro("biases", &mane::NdpGrownGraph::biases)
      .def_ro("node_states", &mane::NdpGrownGraph::node_states)
      .def_ro("active_mask", &mane::NdpGrownGraph::active_mask)
      .def_ro("node_counts", &mane::NdpGrownGraph::node_counts);

  m.def("ndp_num_params", &mane::ndp_num_params, nb::arg("config"));
  m.def("ndp_grow", &mane::ndp_grow, nb::arg("params"), nb::arg("config"), nb::arg("rng_key"));
  m.def("ndp_forward", &mane::ndp_forward, nb::arg("grown"), nb::arg("obs"), nb::arg("config"));

  nb::class_<mane::LifelongNdpConfig>(m, "LifelongNdpConfig")
      .def(nb::init<>())
      .def_rw("ndp", &mane::LifelongNdpConfig::ndp)
      .def_rw("plasticity_hidden", &mane::LifelongNdpConfig::plasticity_hidden)
      .def_rw("eta_scale", &mane::LifelongNdpConfig::eta_scale)
      .def_rw("weight_clamp", &mane::LifelongNdpConfig::weight_clamp)
      .def_rw("modulate_by_reward", &mane::LifelongNdpConfig::modulate_by_reward);

  nb::class_<mane::LifelongNdpGrown>(m, "LifelongNdpGrown")
      .def_ro("graph", &mane::LifelongNdpGrown::graph)
      .def_ro("hebb_coeffs", &mane::LifelongNdpGrown::hebb_coeffs);

  m.def("lifelong_ndp_num_params", &mane::lifelong_ndp_num_params, nb::arg("config"));
  m.def(
      "lifelong_ndp_grow",
      &mane::lifelong_ndp_grow,
      nb::arg("params"),
      nb::arg("config"),
      nb::arg("rng_key"));
  m.def(
      "lifelong_ndp_step",
      &mane::lifelong_ndp_step,
      nb::arg("weights"),
      nb::arg("biases"),
      nb::arg("active_mask"),
      nb::arg("hebb_coeffs"),
      nb::arg("obs"),
      nb::arg("config"),
      nb::arg("reward") = nb::none());

  // --------------------------------------------------------------------------
  // POET & Enhanced POET (Wang et al. 2019 GECCO; Wang et al. 2020 ICML)
  // --------------------------------------------------------------------------
  nb::class_<mane::PoetTerrainParams>(m, "PoetTerrainParams")
      .def(nb::init<>())
      .def_rw("roughness", &mane::PoetTerrainParams::roughness)
      .def_rw("stump_height", &mane::PoetTerrainParams::stump_height)
      .def_rw("stump_spacing", &mane::PoetTerrainParams::stump_spacing)
      .def_rw("pit_width", &mane::PoetTerrainParams::pit_width)
      .def_rw("stair_height", &mane::PoetTerrainParams::stair_height)
      .def_rw("terrain_seed", &mane::PoetTerrainParams::terrain_seed);

  nb::class_<mane::PoetTerrainField>(m, "PoetTerrainField")
      .def_ro("heights", &mane::PoetTerrainField::heights)
      .def_ro("pit_mask", &mane::PoetTerrainField::pit_mask)
      .def_ro("dx", &mane::PoetTerrainField::dx)
      .def_ro("x_start", &mane::PoetTerrainField::x_start)
      .def_ro("course_len", &mane::PoetTerrainField::course_len);

  nb::class_<mane::PoetWalkerTrajectory>(m, "PoetWalkerTrajectory")
      .def_ro("torso_xyth", &mane::PoetWalkerTrajectory::torso_xyth)
      .def_ro("keypoints", &mane::PoetWalkerTrajectory::keypoints)
      .def_ro("contacts", &mane::PoetWalkerTrajectory::contacts)
      .def_ro("rewards", &mane::PoetWalkerTrajectory::rewards)
      .def_ro("total_return", &mane::PoetWalkerTrajectory::total_return)
      .def_ro("distance_x", &mane::PoetWalkerTrajectory::distance_x)
      .def_ro("steps", &mane::PoetWalkerTrajectory::steps)
      .def_ro("fell", &mane::PoetWalkerTrajectory::fell);

  m.def(
      "poet_build_direct_terrain",
      &mane::poet_build_direct_terrain,
      nb::arg("params"),
      nb::arg("num_samples") = 220,
      nb::arg("dx") = 0.25f,
      nb::arg("x_start") = -2.0f,
      nb::arg("course_len") = 40.0f);
  m.def(
      "poet_build_cppn_terrain",
      &mane::poet_build_cppn_terrain,
      nb::arg("cppn_genome"),
      nb::arg("cppn_config"),
      nb::arg("difficulty_scale") = 1.0f,
      nb::arg("pit_threshold") = 0.78f,
      nb::arg("num_samples") = 220,
      nb::arg("dx") = 0.25f,
      nb::arg("x_start") = -2.0f,
      nb::arg("course_len") = 40.0f);
  m.def(
      "poet_walker_rollout_mlp",
      &mane::poet_walker_rollout_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("terrain"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 2,
      nb::arg("max_steps") = 400);
  m.def(
      "poet_walker_record_mlp",
      &mane::poet_walker_record_mlp,
      nb::arg("params"),
      nb::arg("layer_sizes"),
      nb::arg("terrain"),
      nb::arg("rng_key"),
      nb::arg("max_steps") = 400);
  m.def(
      "poet_pata_ec_descriptors",
      &mane::poet_pata_ec_descriptors,
      nb::arg("score_matrix"),
      nb::arg("mc_lower"),
      nb::arg("mc_upper"));
  m.def(
      "poet_knn_novelty",
      &mane::poet_knn_novelty,
      nb::arg("candidate_vecs"),
      nb::arg("archive_vecs"),
      nb::arg("k") = 5);

  // --------------------------------------------------------------------------
  // Chapter 10: Evolutionary Neural Architecture Search (ENAS)
  //   Backprop NEAT bridge, RecurrentNAS (RNN/LSTM Cells), AmoebaNet
  //   Regularized Evolution, Multi-Objective NSGA-Net, Multitask Soft-Ordering
  // --------------------------------------------------------------------------
  m.def(
      "neat_get_trainable_params",
      &mane::neat_get_trainable_params,
      nb::arg("genome"));
  m.def(
      "neat_set_trainable_params",
      &mane::neat_set_trainable_params,
      nb::arg("genome"),
      nb::arg("conn_weights"),
      nb::arg("node_biases"),
      nb::arg("clamp_val") = 8.0f);
  m.def(
      "neat_with_population",
      &mane::neat_with_population,
      nb::arg("state"),
      nb::arg("population"));

  nb::enum_<mane::RnnNodeOp>(m, "RnnNodeOp")
      .value("InputX", mane::RnnNodeOp::InputX)
      .value("InputH", mane::RnnNodeOp::InputH)
      .value("InputC", mane::RnnNodeOp::InputC)
      .value("Add", mane::RnnNodeOp::Add)
      .value("Mul", mane::RnnNodeOp::Mul)
      .value("Sub", mane::RnnNodeOp::Sub)
      .value("Tanh", mane::RnnNodeOp::Tanh)
      .value("Sigmoid", mane::RnnNodeOp::Sigmoid)
      .value("ReLU", mane::RnnNodeOp::ReLU)
      .value("SiLU", mane::RnnNodeOp::SiLU)
      .value("Blend", mane::RnnNodeOp::Blend);

  nb::class_<mane::RnnCellNode>(m, "RnnCellNode")
      .def(nb::init<>())
      .def_rw("id", &mane::RnnCellNode::id)
      .def_rw("op", &mane::RnnCellNode::op)
      .def_rw("is_input", &mane::RnnCellNode::is_input)
      .def_rw("is_output_h", &mane::RnnCellNode::is_output_h)
      .def_rw("is_output_c", &mane::RnnCellNode::is_output_c);

  nb::class_<mane::RnnCellEdge>(m, "RnnCellEdge")
      .def(nb::init<>())
      .def_rw("in_node", &mane::RnnCellEdge::in_node)
      .def_rw("out_node", &mane::RnnCellEdge::out_node)
      .def_rw("enabled", &mane::RnnCellEdge::enabled);

  nb::class_<mane::RnnCellGenome>(m, "RnnCellGenome")
      .def(nb::init<>())
      .def_rw("id", &mane::RnnCellGenome::id)
      .def_rw("parent_id", &mane::RnnCellGenome::parent_id)
      .def_rw("nodes", &mane::RnnCellGenome::nodes)
      .def_rw("edges", &mane::RnnCellGenome::edges)
      .def_rw("hidden_size", &mane::RnnCellGenome::hidden_size)
      .def_rw("learning_rate", &mane::RnnCellGenome::learning_rate)
      .def_rw("fitness", &mane::RnnCellGenome::fitness)
      .def_rw("num_gates", &mane::RnnCellGenome::num_gates)
      .def_rw("depth", &mane::RnnCellGenome::depth);

  nb::class_<mane::RnnNasConfig>(m, "RnnNasConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::RnnNasConfig::popsize)
      .def_rw("tournament_size", &mane::RnnNasConfig::tournament_size)
      .def_rw("max_nodes", &mane::RnnNasConfig::max_nodes)
      .def_rw("hidden_size", &mane::RnnNasConfig::hidden_size)
      .def_rw("use_cell_state", &mane::RnnNasConfig::use_cell_state)
      .def_rw("add_node_rate", &mane::RnnNasConfig::add_node_rate)
      .def_rw("add_edge_rate", &mane::RnnNasConfig::add_edge_rate)
      .def_rw("mutate_op_rate", &mane::RnnNasConfig::mutate_op_rate)
      .def_rw("mutate_lr_rate", &mane::RnnNasConfig::mutate_lr_rate)
      .def_rw("crossover_rate", &mane::RnnNasConfig::crossover_rate)
      .def_rw("lr_min", &mane::RnnNasConfig::lr_min)
      .def_rw("lr_max", &mane::RnnNasConfig::lr_max)
      .def_rw("elitism", &mane::RnnNasConfig::elitism);

  nb::class_<mane::RnnNasState>(m, "RnnNasState")
      .def_ro("population", &mane::RnnNasState::population)
      .def_ro("best_genome", &mane::RnnNasState::best_genome)
      .def_ro("best_fitness", &mane::RnnNasState::best_fitness)
      .def_ro("has_best", &mane::RnnNasState::has_best)
      .def_ro("generation", &mane::RnnNasState::generation);

  m.def("rnn_cell_lstm_seed", &mane::rnn_cell_lstm_seed, nb::arg("hidden_size") = 32, nb::arg("lr") = 5e-3f);
  m.def("rnn_cell_gru_seed", &mane::rnn_cell_gru_seed, nb::arg("hidden_size") = 32, nb::arg("lr") = 5e-3f);
  m.def("rnn_cell_simple_seed", &mane::rnn_cell_simple_seed, nb::arg("hidden_size") = 32, nb::arg("lr") = 5e-3f);
  m.def("rnn_cell_topo_order", &mane::rnn_cell_topo_order, nb::arg("genome"));
  m.def("rnn_nas_init", &mane::rnn_nas_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("rnn_nas_ask", &mane::rnn_nas_ask, nb::arg("state"));
  m.def("rnn_nas_tell", &mane::rnn_nas_tell, nb::arg("state"), nb::arg("fitness"), nb::arg("config"));

  nb::enum_<mane::AmoebaOp>(m, "AmoebaOp")
      .value("Identity", mane::AmoebaOp::Identity)
      .value("Zero", mane::AmoebaOp::Zero)
      .value("SepConv3x3", mane::AmoebaOp::SepConv3x3)
      .value("SepConv5x5", mane::AmoebaOp::SepConv5x5)
      .value("DilConv3x3", mane::AmoebaOp::DilConv3x3)
      .value("Conv1x1", mane::AmoebaOp::Conv1x1)
      .value("AvgPool3x3", mane::AmoebaOp::AvgPool3x3)
      .value("MaxPool3x3", mane::AmoebaOp::MaxPool3x3);

  nb::class_<mane::AmoebaBlock>(m, "AmoebaBlock")
      .def(nb::init<>())
      .def_rw("in1", &mane::AmoebaBlock::in1)
      .def_rw("op1", &mane::AmoebaBlock::op1)
      .def_rw("in2", &mane::AmoebaBlock::in2)
      .def_rw("op2", &mane::AmoebaBlock::op2);

  nb::class_<mane::AmoebaCellGenome>(m, "AmoebaCellGenome")
      .def(nb::init<>())
      .def_rw("id", &mane::AmoebaCellGenome::id)
      .def_rw("parent_id", &mane::AmoebaCellGenome::parent_id)
      .def_rw("birth_step", &mane::AmoebaCellGenome::birth_step)
      .def_rw("normal_blocks", &mane::AmoebaCellGenome::normal_blocks)
      .def_rw("reduce_blocks", &mane::AmoebaCellGenome::reduce_blocks)
      .def_rw("base_channels", &mane::AmoebaCellGenome::base_channels)
      .def_rw("learning_rate", &mane::AmoebaCellGenome::learning_rate)
      .def_rw("fitness", &mane::AmoebaCellGenome::fitness)
      .def_rw("accuracy", &mane::AmoebaCellGenome::accuracy)
      .def_rw("param_count", &mane::AmoebaCellGenome::param_count)
      .def_rw("flops_k", &mane::AmoebaCellGenome::flops_k);

  nb::class_<mane::AmoebaConfig>(m, "AmoebaConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::AmoebaConfig::popsize)
      .def_rw("sample_size", &mane::AmoebaConfig::sample_size)
      .def_rw("num_blocks", &mane::AmoebaConfig::num_blocks)
      .def_rw("base_channels", &mane::AmoebaConfig::base_channels)
      .def_rw("num_cells", &mane::AmoebaConfig::num_cells)
      .def_rw("input_hw", &mane::AmoebaConfig::input_hw)
      .def_rw("op_mutate_prob", &mane::AmoebaConfig::op_mutate_prob)
      .def_rw("lr_mutate_prob", &mane::AmoebaConfig::lr_mutate_prob)
      .def_rw("lr_min", &mane::AmoebaConfig::lr_min)
      .def_rw("lr_max", &mane::AmoebaConfig::lr_max);

  nb::class_<mane::AmoebaState>(m, "AmoebaState")
      .def_ro("queue", &mane::AmoebaState::queue)
      .def_ro("history", &mane::AmoebaState::history)
      .def_ro("best_genome", &mane::AmoebaState::best_genome)
      .def_ro("best_fitness", &mane::AmoebaState::best_fitness)
      .def_ro("has_best", &mane::AmoebaState::has_best)
      .def_ro("step", &mane::AmoebaState::step);

  m.def(
      "amoeba_estimate_cost",
      &mane::amoeba_estimate_cost,
      nb::arg("genome"),
      nb::arg("input_channels") = 3,
      nb::arg("input_hw") = 16,
      nb::arg("num_classes") = 4);
  m.def("amoeba_init", &mane::amoeba_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("amoeba_propose", &mane::amoeba_propose, nb::arg("state"), nb::arg("config"));
  m.def("amoeba_tell_one", &mane::amoeba_tell_one, nb::arg("state"), nb::arg("evaluated_child"), nb::arg("config"));
  m.def("amoeba_ask_batch", &mane::amoeba_ask_batch, nb::arg("state"), nb::arg("batch_size"), nb::arg("config"));
  m.def("amoeba_tell_batch", &mane::amoeba_tell_batch, nb::arg("state"), nb::arg("evaluated_children"), nb::arg("config"));

  m.def(
      "mo_hypervolume_2d",
      &mane::mo_hypervolume_2d,
      nb::arg("points"),
      nb::arg("ref_x") = 0.0f,
      nb::arg("ref_y") = 0.0f);

  nb::class_<mane::MoNasConfig>(m, "MoNasConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::MoNasConfig::popsize)
      .def_rw("offspring_size", &mane::MoNasConfig::offspring_size)
      .def_rw("num_blocks", &mane::MoNasConfig::num_blocks)
      .def_rw("base_channels", &mane::MoNasConfig::base_channels)
      .def_rw("channel_choices", &mane::MoNasConfig::channel_choices)
      .def_rw("crossover_rate", &mane::MoNasConfig::crossover_rate)
      .def_rw("op_mutate_prob", &mane::MoNasConfig::op_mutate_prob)
      .def_rw("channel_mutate_prob", &mane::MoNasConfig::channel_mutate_prob)
      .def_rw("ref_accuracy", &mane::MoNasConfig::ref_accuracy)
      .def_rw("ref_neg_log_params", &mane::MoNasConfig::ref_neg_log_params);

  nb::class_<mane::MoNasState>(m, "MoNasState")
      .def_ro("population", &mane::MoNasState::population)
      .def_ro("ranks", &mane::MoNasState::ranks)
      .def_ro("crowding", &mane::MoNasState::crowding)
      .def_ro("pareto_front", &mane::MoNasState::pareto_front)
      .def_ro("hypervolume", &mane::MoNasState::hypervolume)
      .def_ro("generation", &mane::MoNasState::generation);

  m.def("monas_init", &mane::monas_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("monas_ask", &mane::monas_ask, nb::arg("state"), nb::arg("config"));
  m.def("monas_tell", &mane::monas_tell, nb::arg("state"), nb::arg("evaluated_offspring"), nb::arg("config"));

  nb::enum_<mane::SoftModuleType>(m, "SoftModuleType")
      .value("Linear", mane::SoftModuleType::Linear)
      .value("Residual", mane::SoftModuleType::Residual)
      .value("Bottleneck", mane::SoftModuleType::Bottleneck)
      .value("Gated", mane::SoftModuleType::Gated);

  nb::class_<mane::SoftModuleSpec>(m, "SoftModuleSpec")
      .def(nb::init<>())
      .def_rw("type", &mane::SoftModuleSpec::type)
      .def_rw("activation", &mane::SoftModuleSpec::activation)
      .def_rw("dropout", &mane::SoftModuleSpec::dropout);

  nb::class_<mane::SoftOrderGenome>(m, "SoftOrderGenome")
      .def(nb::init<>())
      .def_rw("id", &mane::SoftOrderGenome::id)
      .def_rw("parent_id", &mane::SoftOrderGenome::parent_id)
      .def_rw("num_tasks", &mane::SoftOrderGenome::num_tasks)
      .def_rw("num_modules", &mane::SoftOrderGenome::num_modules)
      .def_rw("depth", &mane::SoftOrderGenome::depth)
      .def_rw("hidden_dim", &mane::SoftOrderGenome::hidden_dim)
      .def_rw("modules", &mane::SoftOrderGenome::modules)
      .def_rw("routing_logits", &mane::SoftOrderGenome::routing_logits)
      .def_rw("learning_rate", &mane::SoftOrderGenome::learning_rate)
      .def_rw("routing_temperature", &mane::SoftOrderGenome::routing_temperature)
      .def_rw("mean_accuracy", &mane::SoftOrderGenome::mean_accuracy)
      .def_rw("task_accuracies", &mane::SoftOrderGenome::task_accuracies)
      .def_rw("fitness", &mane::SoftOrderGenome::fitness);

  nb::class_<mane::MultitaskNasConfig>(m, "MultitaskNasConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::MultitaskNasConfig::popsize)
      .def_rw("num_tasks", &mane::MultitaskNasConfig::num_tasks)
      .def_rw("num_modules", &mane::MultitaskNasConfig::num_modules)
      .def_rw("depth", &mane::MultitaskNasConfig::depth)
      .def_rw("hidden_dim", &mane::MultitaskNasConfig::hidden_dim)
      .def_rw("tournament_size", &mane::MultitaskNasConfig::tournament_size)
      .def_rw("elitism", &mane::MultitaskNasConfig::elitism)
      .def_rw("module_mutate_rate", &mane::MultitaskNasConfig::module_mutate_rate)
      .def_rw("routing_mutate_rate", &mane::MultitaskNasConfig::routing_mutate_rate)
      .def_rw("routing_mutate_std", &mane::MultitaskNasConfig::routing_mutate_std)
      .def_rw("crossover_rate", &mane::MultitaskNasConfig::crossover_rate)
      .def_rw("lr_min", &mane::MultitaskNasConfig::lr_min)
      .def_rw("lr_max", &mane::MultitaskNasConfig::lr_max);

  nb::class_<mane::MultitaskNasState>(m, "MultitaskNasState")
      .def_ro("population", &mane::MultitaskNasState::population)
      .def_ro("best_genome", &mane::MultitaskNasState::best_genome)
      .def_ro("best_fitness", &mane::MultitaskNasState::best_fitness)
      .def_ro("has_best", &mane::MultitaskNasState::has_best)
      .def_ro("generation", &mane::MultitaskNasState::generation);

  m.def("mtnas_init", &mane::mtnas_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("mtnas_ask", &mane::mtnas_ask, nb::arg("state"));
  m.def("mtnas_tell", &mane::mtnas_tell, nb::arg("state"), nb::arg("evaluated_pop"), nb::arg("config"));

  // --------------------------------------------------------------------------
  // Chapter 11: Evolutionary Meta-Learning
  //   GLO (Evolved Loss Trees), PANGAEA (Evolved Parametric Activations),
  //   PBT + Evolved Augmentation Schedules, Fused Metal Hebbian Plasticity
  // --------------------------------------------------------------------------
  nb::enum_<mane::GloOp>(m, "GloOp")
      .value("TargetY", mane::GloOp::TargetY)
      .value("PredP", mane::GloOp::PredP)
      .value("Const", mane::GloOp::Const)
      .value("Neg", mane::GloOp::Neg)
      .value("Abs", mane::GloOp::Abs)
      .value("Log", mane::GloOp::Log)
      .value("Exp", mane::GloOp::Exp)
      .value("Square", mane::GloOp::Square)
      .value("Sqrt", mane::GloOp::Sqrt)
      .value("Tanh", mane::GloOp::Tanh)
      .value("Add", mane::GloOp::Add)
      .value("Sub", mane::GloOp::Sub)
      .value("Mul", mane::GloOp::Mul)
      .value("Div", mane::GloOp::Div)
      .value("Max", mane::GloOp::Max)
      .value("Min", mane::GloOp::Min);

  nb::class_<mane::GloNode>(m, "GloNode")
      .def(nb::init<>())
      .def_rw("op", &mane::GloNode::op)
      .def_rw("left", &mane::GloNode::left)
      .def_rw("right", &mane::GloNode::right)
      .def_rw("const_val", &mane::GloNode::const_val);

  nb::class_<mane::GloGenome>(m, "GloGenome")
      .def(nb::init<>())
      .def_rw("id", &mane::GloGenome::id)
      .def_rw("parent_id", &mane::GloGenome::parent_id)
      .def_rw("nodes", &mane::GloGenome::nodes)
      .def_rw("fitness", &mane::GloGenome::fitness)
      .def_rw("val_accuracy", &mane::GloGenome::val_accuracy)
      .def_rw("expr_str", &mane::GloGenome::expr_str);

  nb::class_<mane::GloConfig>(m, "GloConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::GloConfig::popsize)
      .def_rw("max_depth", &mane::GloConfig::max_depth)
      .def_rw("tournament_size", &mane::GloConfig::tournament_size)
      .def_rw("elitism", &mane::GloConfig::elitism)
      .def_rw("crossover_rate", &mane::GloConfig::crossover_rate)
      .def_rw("mutate_rate", &mane::GloConfig::mutate_rate);

  nb::class_<mane::GloState>(m, "GloState")
      .def_ro("population", &mane::GloState::population)
      .def_ro("best_genome", &mane::GloState::best_genome)
      .def_ro("best_fitness", &mane::GloState::best_fitness)
      .def_ro("has_best", &mane::GloState::has_best)
      .def_ro("generation", &mane::GloState::generation);

  m.def("glo_ce_seed", &mane::glo_ce_seed);
  m.def("glo_mse_seed", &mane::glo_mse_seed);
  m.def("glo_baikal_seed", &mane::glo_baikal_seed);
  m.def("glo_format_expr", &mane::glo_format_expr, nb::arg("genome"));
  m.def("glo_init", &mane::glo_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("glo_ask", &mane::glo_ask, nb::arg("state"));
  m.def("glo_tell", &mane::glo_tell, nb::arg("state"), nb::arg("fitness"), nb::arg("val_accuracy"), nb::arg("config"));

  nb::enum_<mane::PangaeaOp>(m, "PangaeaOp")
      .value("InputX", mane::PangaeaOp::InputX)
      .value("Neg", mane::PangaeaOp::Neg)
      .value("Abs", mane::PangaeaOp::Abs)
      .value("Square", mane::PangaeaOp::Square)
      .value("ReLU", mane::PangaeaOp::ReLU)
      .value("Sigmoid", mane::PangaeaOp::Sigmoid)
      .value("Tanh", mane::PangaeaOp::Tanh)
      .value("Sin", mane::PangaeaOp::Sin)
      .value("Softplus", mane::PangaeaOp::Softplus)
      .value("Swish", mane::PangaeaOp::Swish)
      .value("ELU", mane::PangaeaOp::ELU)
      .value("Erf", mane::PangaeaOp::Erf)
      .value("Add", mane::PangaeaOp::Add)
      .value("Sub", mane::PangaeaOp::Sub)
      .value("Mul", mane::PangaeaOp::Mul)
      .value("Max", mane::PangaeaOp::Max)
      .value("Min", mane::PangaeaOp::Min);

  nb::class_<mane::PangaeaNode>(m, "PangaeaNode")
      .def(nb::init<>())
      .def_rw("op", &mane::PangaeaNode::op)
      .def_rw("left", &mane::PangaeaNode::left)
      .def_rw("right", &mane::PangaeaNode::right)
      .def_rw("param", &mane::PangaeaNode::param);

  nb::class_<mane::PangaeaGenome>(m, "PangaeaGenome")
      .def(nb::init<>())
      .def_rw("id", &mane::PangaeaGenome::id)
      .def_rw("parent_id", &mane::PangaeaGenome::parent_id)
      .def_rw("nodes", &mane::PangaeaGenome::nodes)
      .def_rw("fitness", &mane::PangaeaGenome::fitness)
      .def_rw("val_accuracy", &mane::PangaeaGenome::val_accuracy)
      .def_rw("expr_str", &mane::PangaeaGenome::expr_str);

  nb::class_<mane::PangaeaConfig>(m, "PangaeaConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::PangaeaConfig::popsize)
      .def_rw("max_depth", &mane::PangaeaConfig::max_depth)
      .def_rw("tournament_size", &mane::PangaeaConfig::tournament_size)
      .def_rw("elitism", &mane::PangaeaConfig::elitism)
      .def_rw("mutate_rate", &mane::PangaeaConfig::mutate_rate)
      .def_rw("crossover_rate", &mane::PangaeaConfig::crossover_rate);

  nb::class_<mane::PangaeaState>(m, "PangaeaState")
      .def_ro("population", &mane::PangaeaState::population)
      .def_ro("best_genome", &mane::PangaeaState::best_genome)
      .def_ro("best_fitness", &mane::PangaeaState::best_fitness)
      .def_ro("has_best", &mane::PangaeaState::has_best)
      .def_ro("generation", &mane::PangaeaState::generation);

  m.def("pangaea_relu_seed", &mane::pangaea_relu_seed);
  m.def("pangaea_swish_seed", &mane::pangaea_swish_seed);
  m.def("pangaea_mish_seed", &mane::pangaea_mish_seed);
  m.def("pangaea_format_expr", &mane::pangaea_format_expr, nb::arg("genome"));
  m.def("pangaea_init", &mane::pangaea_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("pangaea_ask", &mane::pangaea_ask, nb::arg("state"));
  m.def("pangaea_tell", &mane::pangaea_tell, nb::arg("state"), nb::arg("fitness"), nb::arg("val_accuracy"), nb::arg("config"));

  nb::class_<mane::PbtHyperparams>(m, "PbtHyperparams")
      .def(nb::init<>())
      .def_rw("learning_rate", &mane::PbtHyperparams::learning_rate)
      .def_rw("weight_decay", &mane::PbtHyperparams::weight_decay)
      .def_rw("dropout", &mane::PbtHyperparams::dropout)
      .def_rw("aug_noise_std", &mane::PbtHyperparams::aug_noise_std)
      .def_rw("aug_cutout_prob", &mane::PbtHyperparams::aug_cutout_prob)
      .def_rw("aug_shift_frac", &mane::PbtHyperparams::aug_shift_frac)
      .def_rw("aug_mixup_alpha", &mane::PbtHyperparams::aug_mixup_alpha);

  nb::class_<mane::PbtMember>(m, "PbtMember")
      .def(nb::init<>())
      .def_ro("id", &mane::PbtMember::id)
      .def_ro("donor_id", &mane::PbtMember::donor_id)
      .def_ro("hparams", &mane::PbtMember::hparams)
      .def_ro("fitness", &mane::PbtMember::fitness)
      .def_ro("val_accuracy", &mane::PbtMember::val_accuracy)
      .def_ro("step", &mane::PbtMember::step)
      .def_ro("exploited", &mane::PbtMember::exploited);

  nb::class_<mane::PbtConfig>(m, "PbtConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::PbtConfig::popsize)
      .def_rw("exploit_fraction", &mane::PbtConfig::exploit_fraction)
      .def_rw("perturb_prob", &mane::PbtConfig::perturb_prob)
      .def_rw("resample_prob", &mane::PbtConfig::resample_prob)
      .def_rw("lr_min", &mane::PbtConfig::lr_min)
      .def_rw("lr_max", &mane::PbtConfig::lr_max)
      .def_rw("wd_min", &mane::PbtConfig::wd_min)
      .def_rw("wd_max", &mane::PbtConfig::wd_max)
      .def_rw("max_dropout", &mane::PbtConfig::max_dropout)
      .def_rw("max_noise_std", &mane::PbtConfig::max_noise_std)
      .def_rw("max_cutout_prob", &mane::PbtConfig::max_cutout_prob)
      .def_rw("max_shift_frac", &mane::PbtConfig::max_shift_frac)
      .def_rw("max_mixup_alpha", &mane::PbtConfig::max_mixup_alpha);

  nb::class_<mane::PbtStepResult>(m, "PbtStepResult")
      .def_ro("donor_indices", &mane::PbtStepResult::donor_indices)
      .def_ro("exploited", &mane::PbtStepResult::exploited);

  nb::class_<mane::PbtState>(m, "PbtState")
      .def_ro("members", &mane::PbtState::members)
      .def_ro("best_idx", &mane::PbtState::best_idx)
      .def_ro("best_fitness", &mane::PbtState::best_fitness)
      .def_ro("round", &mane::PbtState::round);

  m.def("pbt_init", &mane::pbt_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def(
      "pbt_exploit_and_explore",
      &mane::pbt_exploit_and_explore,
      nb::arg("state"),
      nb::arg("fitness"),
      nb::arg("val_accuracy"),
      nb::arg("config"));

  nb::class_<mane::HebbianEpisodeTrace>(m, "HebbianEpisodeTrace")
      .def_ro("states", &mane::HebbianEpisodeTrace::states)
      .def_ro("weight_norms", &mane::HebbianEpisodeTrace::weight_norms)
      .def_ro("w1_snapshots", &mane::HebbianEpisodeTrace::w1_snapshots)
      .def_ro("total_return", &mane::HebbianEpisodeTrace::total_return)
      .def_ro("steps", &mane::HebbianEpisodeTrace::steps);

  m.def(
      "hebbian_mlp_num_params",
      &mane::hebbian_mlp_num_params,
      nb::arg("in_dim"),
      nb::arg("hidden_dim"),
      nb::arg("out_dim"));
  m.def(
      "hebbian_cartpole_rollout",
      &mane::hebbian_cartpole_rollout,
      nb::arg("hebb_params"),
      nb::arg("hidden_dim"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 500,
      nb::arg("flip_step") = 0,
      nb::arg("init_weight_scale") = 0.15f,
      nb::arg("weight_clamp") = 4.0f);
  m.def(
      "hebbian_cartpole_record",
      &mane::hebbian_cartpole_record,
      nb::arg("hebb_params_1d"),
      nb::arg("hidden_dim"),
      nb::arg("seed") = 0,
      nb::arg("max_steps") = 500,
      nb::arg("flip_step") = 0,
      nb::arg("init_weight_scale") = 0.15f,
      nb::arg("weight_clamp") = 4.0f);

  nb::class_<mane::CartPoleOodConfig>(m, "CartPoleOodConfig")
      .def(nb::init<>())
      .def_rw("gravity", &mane::CartPoleOodConfig::gravity)
      .def_rw("pole_length", &mane::CartPoleOodConfig::pole_length)
      .def_rw("mass_pole", &mane::CartPoleOodConfig::mass_pole)
      .def_rw("force_left", &mane::CartPoleOodConfig::force_left)
      .def_rw("force_right", &mane::CartPoleOodConfig::force_right)
      .def_rw("wind_force", &mane::CartPoleOodConfig::wind_force)
      .def_rw("obs_noise_std", &mane::CartPoleOodConfig::obs_noise_std)
      .def_rw("obs_theta_bias", &mane::CartPoleOodConfig::obs_theta_bias)
      .def_rw("perturb_step", &mane::CartPoleOodConfig::perturb_step)
      .def_rw("flip_step", &mane::CartPoleOodConfig::flip_step)
      .def_rw("start_flipped", &mane::CartPoleOodConfig::start_flipped)
      .def_rw("random_polarity", &mane::CartPoleOodConfig::random_polarity);

  m.def(
      "hebbian_cartpole_ood_rollout",
      &mane::hebbian_cartpole_ood_rollout,
      nb::arg("hebb_params"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 500,
      nb::arg("init_weight_scale") = 0.15f,
      nb::arg("weight_clamp") = 4.0f);
  m.def(
      "hebbian_cartpole_ood_record",
      &mane::hebbian_cartpole_ood_record,
      nb::arg("hebb_params_1d"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("seed") = 0,
      nb::arg("max_steps") = 500,
      nb::arg("init_weight_scale") = 0.15f,
      nb::arg("weight_clamp") = 4.0f);
  m.def(
      "static_cartpole_mlp_num_params",
      &mane::static_cartpole_mlp_num_params,
      nb::arg("hidden_dim"));
  m.def(
      "static_cartpole_ood_rollout",
      &mane::static_cartpole_ood_rollout,
      nb::arg("static_params"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("rng_key"),
      nb::arg("num_episodes") = 4,
      nb::arg("max_steps") = 500);
  m.def(
      "static_cartpole_ood_record",
      &mane::static_cartpole_ood_record,
      nb::arg("static_params_1d"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("seed") = 0,
      nb::arg("max_steps") = 500);

  nb::class_<mane::LifetimeEpisodeTrace>(m, "LifetimeEpisodeTrace")
      .def_ro("trial_returns", &mane::LifetimeEpisodeTrace::trial_returns)
      .def_ro("states", &mane::LifetimeEpisodeTrace::states)
      .def_ro("trial_ids", &mane::LifetimeEpisodeTrace::trial_ids)
      .def_ro("neuromod", &mane::LifetimeEpisodeTrace::neuromod)
      .def_ro("weight_norms", &mane::LifetimeEpisodeTrace::weight_norms)
      .def_ro("w1_trial_end", &mane::LifetimeEpisodeTrace::w1_trial_end)
      .def_ro("total_steps", &mane::LifetimeEpisodeTrace::total_steps);

  m.def("lifetime_hebbian_num_params", &mane::lifetime_hebbian_num_params, nb::arg("hidden_dim"));
  m.def("lifetime_static_num_params", &mane::lifetime_static_num_params, nb::arg("hidden_dim"));
  m.def(
      "lifetime_hebbian_cartpole_rollout",
      &mane::lifetime_hebbian_cartpole_rollout,
      nb::arg("hebb_params"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("rng_key"),
      nb::arg("num_lifetimes") = 4,
      nb::arg("num_trials") = 6,
      nb::arg("max_steps") = 400,
      nb::arg("flip_trial") = 0,
      nb::arg("init_weight_scale") = 0.15f,
      nb::arg("weight_clamp") = 4.0f);
  m.def(
      "lifetime_static_cartpole_rollout",
      &mane::lifetime_static_cartpole_rollout,
      nb::arg("static_params"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("rng_key"),
      nb::arg("num_lifetimes") = 4,
      nb::arg("num_trials") = 6,
      nb::arg("max_steps") = 400,
      nb::arg("flip_trial") = 0);
  m.def(
      "lifetime_hebbian_cartpole_record",
      &mane::lifetime_hebbian_cartpole_record,
      nb::arg("hebb_params_1d"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("seed") = 0,
      nb::arg("num_trials") = 6,
      nb::arg("max_steps") = 400,
      nb::arg("flip_trial") = 0,
      nb::arg("init_weight_scale") = 0.15f,
      nb::arg("weight_clamp") = 4.0f);
  m.def(
      "lifetime_static_cartpole_record",
      &mane::lifetime_static_cartpole_record,
      nb::arg("static_params_1d"),
      nb::arg("hidden_dim"),
      nb::arg("ood"),
      nb::arg("seed") = 0,
      nb::arg("num_trials") = 6,
      nb::arg("max_steps") = 400,
      nb::arg("flip_trial") = 0);

  // --------------------------------------------------------------------------
  // ES-MAML (Song et al., 2020 ICLR): Hessian-Free Zero-Order Meta-Learning
  // --------------------------------------------------------------------------
  nb::class_<mane::EsMamlNavTrace>(m, "EsMamlNavTrace")
      .def_ro("pre_traj", &mane::EsMamlNavTrace::pre_traj)
      .def_ro("post_traj", &mane::EsMamlNavTrace::post_traj)
      .def_ro("adapted_params", &mane::EsMamlNavTrace::adapted_params)
      .def_ro("step_returns", &mane::EsMamlNavTrace::step_returns)
      .def_ro("pre_return", &mane::EsMamlNavTrace::pre_return)
      .def_ro("post_return", &mane::EsMamlNavTrace::post_return);

  m.def("es_maml_nav_num_params", &mane::es_maml_nav_num_params, nb::arg("hidden_dim"));
  m.def(
      "es_maml_nav_eval",
      &mane::es_maml_nav_eval,
      nb::arg("meta_params"),
      nb::arg("hidden_dim"),
      nb::arg("goals"),
      nb::arg("rng_key"),
      nb::arg("inner_steps") = 1,
      nb::arg("inner_pop") = 16,
      nb::arg("inner_sigma") = 0.25f,
      nb::arg("inner_lr") = 0.35f,
      nb::arg("horizon") = 30,
      nb::arg("hill_climb") = false);
  m.def(
      "es_maml_nav_adapt_and_record",
      &mane::es_maml_nav_adapt_and_record,
      nb::arg("meta_params_1d"),
      nb::arg("hidden_dim"),
      nb::arg("goal_x"),
      nb::arg("goal_y"),
      nb::arg("seed") = 0,
      nb::arg("inner_steps") = 1,
      nb::arg("inner_pop") = 24,
      nb::arg("inner_sigma") = 0.25f,
      nb::arg("inner_lr") = 0.35f,
      nb::arg("horizon") = 30,
      nb::arg("hill_climb") = false);
  m.def(
      "es_maml_cartpole_eval",
      &mane::es_maml_cartpole_eval,
      nb::arg("meta_params"),
      nb::arg("hidden_dim"),
      nb::arg("tasks"),
      nb::arg("rng_key"),
      nb::arg("inner_steps") = 1,
      nb::arg("inner_pop") = 16,
      nb::arg("inner_sigma") = 0.25f,
      nb::arg("inner_lr") = 0.30f,
      nb::arg("max_steps") = 250);

  // --------------------------------------------------------------------------
  // Adaptive ES-HyperNEAT (Risi & Stanley, 2012) & Evolvable NTMs (2014/2016)
  // --------------------------------------------------------------------------
  nb::class_<mane::AdaptiveESConfig>(m, "AdaptiveESConfig")
      .def(nb::init<>())
      .def_rw("es", &mane::AdaptiveESConfig::es)
      .def_rw("mod_threshold", &mane::AdaptiveESConfig::mod_threshold)
      .def_rw("lr_scale", &mane::AdaptiveESConfig::lr_scale)
      .def_rw("abcd_scale", &mane::AdaptiveESConfig::abcd_scale)
      .def_rw("weight_clamp", &mane::AdaptiveESConfig::weight_clamp)
      .def_rw("max_nodes", &mane::AdaptiveESConfig::max_nodes)
      .def_rw("max_conns", &mane::AdaptiveESConfig::max_conns);

  nb::class_<mane::AdaptiveESEdge>(m, "AdaptiveESEdge")
      .def_ro("src", &mane::AdaptiveESEdge::src)
      .def_ro("dst", &mane::AdaptiveESEdge::dst)
      .def_ro("w0", &mane::AdaptiveESEdge::w0)
      .def_ro("A", &mane::AdaptiveESEdge::A)
      .def_ro("B", &mane::AdaptiveESEdge::B)
      .def_ro("C", &mane::AdaptiveESEdge::C)
      .def_ro("D", &mane::AdaptiveESEdge::D)
      .def_ro("eta", &mane::AdaptiveESEdge::eta);

  nb::class_<mane::AdaptiveESSubstrate>(m, "AdaptiveESSubstrate")
      .def_ro("num_inputs", &mane::AdaptiveESSubstrate::num_inputs)
      .def_ro("num_hidden", &mane::AdaptiveESSubstrate::num_hidden)
      .def_ro("num_outputs", &mane::AdaptiveESSubstrate::num_outputs)
      .def_ro("node_coords", &mane::AdaptiveESSubstrate::node_coords)
      .def_ro("node_types", &mane::AdaptiveESSubstrate::node_types)
      .def_ro("node_bias", &mane::AdaptiveESSubstrate::node_bias)
      .def_ro("node_is_mod", &mane::AdaptiveESSubstrate::node_is_mod)
      .def_ro("edges", &mane::AdaptiveESSubstrate::edges)
      .def_ro("quad_rects", &mane::AdaptiveESSubstrate::quad_rects);

  nb::class_<mane::AdaptiveESBatch>(m, "AdaptiveESBatch")
      .def_ro("node_bias", &mane::AdaptiveESBatch::node_bias)
      .def_ro("node_is_mod", &mane::AdaptiveESBatch::node_is_mod)
      .def_ro("node_count", &mane::AdaptiveESBatch::node_count)
      .def_ro("edge_w0", &mane::AdaptiveESBatch::edge_w0)
      .def_ro("edge_abcd_eta", &mane::AdaptiveESBatch::edge_abcd_eta)
      .def_ro("num_inputs", &mane::AdaptiveESBatch::num_inputs)
      .def_ro("num_outputs", &mane::AdaptiveESBatch::num_outputs);

  nb::class_<mane::AdaptiveTMazeTrace>(m, "AdaptiveTMazeTrace")
      .def_ro("trial_choices", &mane::AdaptiveTMazeTrace::trial_choices)
      .def_ro("trial_high_arm", &mane::AdaptiveTMazeTrace::trial_high_arm)
      .def_ro("trial_rewards", &mane::AdaptiveTMazeTrace::trial_rewards)
      .def_ro("trial_weights", &mane::AdaptiveTMazeTrace::trial_weights)
      .def_ro("trial_mod_level", &mane::AdaptiveTMazeTrace::trial_mod_level)
      .def_ro("total_reward", &mane::AdaptiveTMazeTrace::total_reward)
      .def_ro("post_switch_acc", &mane::AdaptiveTMazeTrace::post_switch_acc);

  m.def(
      "adaptive_es_develop_genome",
      &mane::adaptive_es_develop_genome,
      nb::arg("cppn"),
      nb::arg("input_coords"),
      nb::arg("output_coords"),
      nb::arg("config"),
      nb::arg("record_quadtree") = false);
  m.def(
      "adaptive_es_develop_batch",
      &mane::adaptive_es_develop_batch,
      nb::arg("cppns"),
      nb::arg("input_coords"),
      nb::arg("output_coords"),
      nb::arg("config"));
  m.def(
      "adaptive_es_tmaze_rollout",
      &mane::adaptive_es_tmaze_rollout,
      nb::arg("batch"),
      nb::arg("rng_key"),
      nb::arg("num_lifetimes") = 4,
      nb::arg("num_trials") = 8,
      nb::arg("switch_trial") = 4,
      nb::arg("weight_clamp") = 4.0f);
  m.def(
      "adaptive_es_tmaze_record",
      &mane::adaptive_es_tmaze_record,
      nb::arg("sub"),
      nb::arg("initial_high_arm") = -1,
      nb::arg("num_trials") = 8,
      nb::arg("switch_trial") = 4,
      nb::arg("weight_clamp") = 4.0f,
      nb::arg("enable_plasticity") = true);

  nb::class_<mane::NtmConfig>(m, "NtmConfig")
      .def(nb::init<>())
      .def_rw("input_dim", &mane::NtmConfig::input_dim)
      .def_rw("output_dim", &mane::NtmConfig::output_dim)
      .def_rw("hidden_dim", &mane::NtmConfig::hidden_dim)
      .def_rw("mem_slots", &mane::NtmConfig::mem_slots)
      .def_rw("mem_width", &mane::NtmConfig::mem_width);

  nb::class_<mane::NtmEpisodeTrace>(m, "NtmEpisodeTrace")
      .def_ro("outputs", &mane::NtmEpisodeTrace::outputs)
      .def_ro("read_weights", &mane::NtmEpisodeTrace::read_weights)
      .def_ro("write_weights", &mane::NtmEpisodeTrace::write_weights)
      .def_ro("memory_hist", &mane::NtmEpisodeTrace::memory_hist)
      .def_ro("mse", &mane::NtmEpisodeTrace::mse)
      .def_ro("bit_accuracy", &mane::NtmEpisodeTrace::bit_accuracy);

  m.def("ntm_num_params", &mane::ntm_num_params, nb::arg("config"));
  m.def(
      "ntm_copy_rollout",
      &mane::ntm_copy_rollout,
      nb::arg("params"),
      nb::arg("config"),
      nb::arg("inputs"),
      nb::arg("targets"),
      nb::arg("mask"));
  m.def(
      "ntm_copy_record",
      &mane::ntm_copy_record,
      nb::arg("params_1d"),
      nb::arg("config"),
      nb::arg("input_seq"),
      nb::arg("target_seq"),
      nb::arg("mask_seq"));

  // --------------------------------------------------------------------------
  // Chapter 13: Synergies with Generative AI
  //   Evolutionary Model Merging (PS: Task Arithmetic, SLERP, TIES, DARE-TIES
  //   & DFS Layer-Stacking) + Platformer Jump-Physics A* Evaluator (LVE)
  // --------------------------------------------------------------------------
  m.def(
      "merge_task_arithmetic",
      &mane::merge_task_arithmetic,
      nb::arg("base"),
      nb::arg("models"),
      nb::arg("weights"));
  m.def(
      "merge_slerp",
      &mane::merge_slerp,
      nb::arg("w_a"),
      nb::arg("w_b"),
      nb::arg("t"));
  m.def(
      "merge_ties",
      &mane::merge_ties,
      nb::arg("base"),
      nb::arg("models"),
      nb::arg("weights"),
      nb::arg("densities"),
      nb::arg("global_scale") = 1.0f);
  m.def(
      "merge_dare_ties",
      &mane::merge_dare_ties,
      nb::arg("base"),
      nb::arg("models"),
      nb::arg("weights"),
      nb::arg("drop_rates"),
      nb::arg("rng_key"),
      nb::arg("global_scale") = 1.0f);

  nb::class_<mane::DfsStepGene>(m, "DfsStepGene")
      .def(nb::init<>())
      .def_rw("model_idx", &mane::DfsStepGene::model_idx)
      .def_rw("layer_idx", &mane::DfsStepGene::layer_idx)
      .def_rw("scale", &mane::DfsStepGene::scale)
      .def_rw("active", &mane::DfsStepGene::active);

  nb::class_<mane::DfsMergeGenome>(m, "DfsMergeGenome")
      .def(nb::init<>())
      .def_rw("id", &mane::DfsMergeGenome::id)
      .def_rw("steps", &mane::DfsMergeGenome::steps)
      .def_rw("head_logits", &mane::DfsMergeGenome::head_logits)
      .def_rw("fitness", &mane::DfsMergeGenome::fitness);

  nb::class_<mane::DfsMergeConfig>(m, "DfsMergeConfig")
      .def(nb::init<>())
      .def_rw("popsize", &mane::DfsMergeConfig::popsize)
      .def_rw("num_models", &mane::DfsMergeConfig::num_models)
      .def_rw("num_layers_per_model", &mane::DfsMergeConfig::num_layers_per_model)
      .def_rw("max_steps", &mane::DfsMergeConfig::max_steps)
      .def_rw("tournament_size", &mane::DfsMergeConfig::tournament_size)
      .def_rw("elitism", &mane::DfsMergeConfig::elitism)
      .def_rw("mutate_rate", &mane::DfsMergeConfig::mutate_rate)
      .def_rw("crossover_rate", &mane::DfsMergeConfig::crossover_rate);

  nb::class_<mane::DfsMergeState>(m, "DfsMergeState")
      .def_ro("population", &mane::DfsMergeState::population)
      .def_ro("best_genome", &mane::DfsMergeState::best_genome)
      .def_ro("best_fitness", &mane::DfsMergeState::best_fitness)
      .def_ro("has_best", &mane::DfsMergeState::has_best)
      .def_ro("generation", &mane::DfsMergeState::generation);

  m.def("dfs_merge_init", &mane::dfs_merge_init, nb::arg("config"), nb::arg("seed") = 0);
  m.def("dfs_merge_ask", &mane::dfs_merge_ask, nb::arg("state"));
  m.def("dfs_merge_tell", &mane::dfs_merge_tell, nb::arg("state"), nb::arg("fitness"), nb::arg("config"));

  nb::class_<mane::PlatformerEvalResult>(m, "PlatformerEvalResult")
      .def_ro("playable", &mane::PlatformerEvalResult::playable)
      .def_ro("progress", &mane::PlatformerEvalResult::progress)
      .def_ro("path_length", &mane::PlatformerEvalResult::path_length)
      .def_ro("num_jumps", &mane::PlatformerEvalResult::num_jumps)
      .def_ro("coins_collected", &mane::PlatformerEvalResult::coins_collected)
      .def_ro("num_hazards", &mane::PlatformerEvalResult::num_hazards)
      .def_ro("num_gaps", &mane::PlatformerEvalResult::num_gaps)
      .def_ro("solid_density", &mane::PlatformerEvalResult::solid_density)
      .def_ro("difficulty", &mane::PlatformerEvalResult::difficulty)
      .def_ro("path_xy", &mane::PlatformerEvalResult::path_xy);

  m.def("evaluate_platformer_level", &mane::evaluate_platformer_level, nb::arg("tile_grid"));
  m.def("evaluate_platformer_batch", &mane::evaluate_platformer_batch, nb::arg("tile_grids"));

  // --------------------------------------------------------------------------
  // Sodarace — Classic SodaConstructor / Sodarace Mass-Spring-Muscle Engine
  // --------------------------------------------------------------------------
  nb::enum_<mane::SodaraceFitnessMode>(m, "SodaraceFitnessMode")
      .value("Distance", mane::SodaraceFitnessMode::Distance)
      .value("Sprint", mane::SodaraceFitnessMode::Sprint)
      .value("Height", mane::SodaraceFitnessMode::Height)
      .value("MaxDistance", mane::SodaraceFitnessMode::MaxDistance)
      .value("AirborneJump", mane::SodaraceFitnessMode::AirborneJump);

  nb::class_<mane::SodaraceConfig>(m, "SodaraceConfig")
      .def(nb::init<>())
      .def_rw("gravity", &mane::SodaraceConfig::gravity)
      .def_rw("air_damping", &mane::SodaraceConfig::air_damping)
      .def_rw("spring_k", &mane::SodaraceConfig::spring_k)
      .def_rw("spring_damping", &mane::SodaraceConfig::spring_damping)
      .def_rw("wave_speed", &mane::SodaraceConfig::wave_speed)
      .def_rw("wave_amplitude", &mane::SodaraceConfig::wave_amplitude)
      .def_rw("wave_phase", &mane::SodaraceConfig::wave_phase)
      .def_rw("surface_friction", &mane::SodaraceConfig::surface_friction)
      .def_rw("surface_restitution", &mane::SodaraceConfig::surface_restitution)
      .def_rw("dt", &mane::SodaraceConfig::dt)
      .def_rw("substeps", &mane::SodaraceConfig::substeps)
      .def_rw("max_steps", &mane::SodaraceConfig::max_steps)
      .def_rw("max_spring_force", &mane::SodaraceConfig::max_spring_force)
      .def_rw("auto_place", &mane::SodaraceConfig::auto_place)
      .def_rw("start_clearance", &mane::SodaraceConfig::start_clearance)
      .def_rw("fitness_mode", &mane::SodaraceConfig::fitness_mode);

  nb::class_<mane::SodaraceTerrain>(m, "SodaraceTerrain")
      .def(nb::init<mx::array, mx::array, float, float, float, bool, float, float, bool, float, std::string>(),
           nb::arg("heights"),
           nb::arg("pit_mask"),
           nb::arg("x_start") = -4.0f,
           nb::arg("dx") = 0.25f,
           nb::arg("finish_x") = 20.0f,
           nb::arg("use_walls") = false,
           nb::arg("wall_x_min") = -3.0f,
           nb::arg("wall_x_max") = 15.0f,
           nb::arg("use_ceiling") = false,
           nb::arg("ceiling_y") = 8.0f,
           nb::arg("name") = "custom")
      .def_rw("heights", &mane::SodaraceTerrain::heights)
      .def_rw("pit_mask", &mane::SodaraceTerrain::pit_mask)
      .def_rw("x_start", &mane::SodaraceTerrain::x_start)
      .def_rw("dx", &mane::SodaraceTerrain::dx)
      .def_rw("finish_x", &mane::SodaraceTerrain::finish_x)
      .def_rw("use_walls", &mane::SodaraceTerrain::use_walls)
      .def_rw("wall_x_min", &mane::SodaraceTerrain::wall_x_min)
      .def_rw("wall_x_max", &mane::SodaraceTerrain::wall_x_max)
      .def_rw("use_ceiling", &mane::SodaraceTerrain::use_ceiling)
      .def_rw("ceiling_y", &mane::SodaraceTerrain::ceiling_y)
      .def_rw("name", &mane::SodaraceTerrain::name);

  nb::class_<mane::SodaraceCreature>(m, "SodaraceCreature")
      .def(nb::init<>())
      .def_rw("name", &mane::SodaraceCreature::name)
      .def_rw("mass_x", &mane::SodaraceCreature::mass_x)
      .def_rw("mass_y", &mane::SodaraceCreature::mass_y)
      .def_rw("mass_weight", &mane::SodaraceCreature::mass_weight)
      .def_rw("mass_fixed", &mane::SodaraceCreature::mass_fixed)
      .def_rw("spring_a", &mane::SodaraceCreature::spring_a)
      .def_rw("spring_b", &mane::SodaraceCreature::spring_b)
      .def_rw("spring_rest", &mane::SodaraceCreature::spring_rest)
      .def_rw("spring_is_muscle", &mane::SodaraceCreature::spring_is_muscle)
      .def_rw("spring_amplitude", &mane::SodaraceCreature::spring_amplitude)
      .def_rw("spring_phase", &mane::SodaraceCreature::spring_phase)
      .def_rw("spring_k_scale", &mane::SodaraceCreature::spring_k_scale);

  nb::class_<mane::SodaraceBatch>(m, "SodaraceBatch")
      .def(nb::init<int, int, int, mx::array, mx::array, mx::array, mx::array, mx::array, mx::array, mx::array>(),
           nb::arg("popsize"),
           nb::arg("max_masses"),
           nb::arg("max_springs"),
           nb::arg("mass_count"),
           nb::arg("spring_count"),
           nb::arg("mass_init_xy"),
           nb::arg("mass_props"),
           nb::arg("spring_nodes"),
           nb::arg("spring_params"),
           nb::arg("spring_stiffness"))
      .def_ro("popsize", &mane::SodaraceBatch::popsize)
      .def_ro("max_masses", &mane::SodaraceBatch::max_masses)
      .def_ro("max_springs", &mane::SodaraceBatch::max_springs)
      .def_ro("mass_count", &mane::SodaraceBatch::mass_count)
      .def_ro("spring_count", &mane::SodaraceBatch::spring_count)
      .def_ro("mass_init_xy", &mane::SodaraceBatch::mass_init_xy)
      .def_ro("mass_props", &mane::SodaraceBatch::mass_props)
      .def_ro("spring_nodes", &mane::SodaraceBatch::spring_nodes)
      .def_ro("spring_params", &mane::SodaraceBatch::spring_params)
      .def_ro("spring_stiffness", &mane::SodaraceBatch::spring_stiffness);

  nb::class_<mane::SodaraceRolloutResult>(m, "SodaraceRolloutResult")
      .def_ro("fitness", &mane::SodaraceRolloutResult::fitness)
      .def_ro("descriptors", &mane::SodaraceRolloutResult::descriptors)
      .def_ro("metrics", &mane::SodaraceRolloutResult::metrics)
      .def_ro("kinematics", &mane::SodaraceRolloutResult::kinematics);

  nb::class_<mane::SodaraceTrajectory>(m, "SodaraceTrajectory")
      .def_ro("mass_xy", &mane::SodaraceTrajectory::mass_xy)
      .def_ro("contacts", &mane::SodaraceTrajectory::contacts)
      .def_ro("muscle_strain", &mane::SodaraceTrajectory::muscle_strain)
      .def_ro("com_xy", &mane::SodaraceTrajectory::com_xy)
      .def_ro("wave_theta", &mane::SodaraceTrajectory::wave_theta)
      .def_ro("descriptors", &mane::SodaraceTrajectory::descriptors)
      .def_ro("kinematics", &mane::SodaraceTrajectory::kinematics)
      .def_ro("start_com_x", &mane::SodaraceTrajectory::start_com_x)
      .def_ro("final_com_x", &mane::SodaraceTrajectory::final_com_x)
      .def_ro("max_com_x", &mane::SodaraceTrajectory::max_com_x)
      .def_ro("max_height", &mane::SodaraceTrajectory::max_height)
      .def_ro("max_airborne", &mane::SodaraceTrajectory::max_airborne)
      .def_ro("total_revolutions", &mane::SodaraceTrajectory::total_revolutions)
      .def_ro("distance", &mane::SodaraceTrajectory::distance)
      .def_ro("fitness", &mane::SodaraceTrajectory::fitness)
      .def_ro("finish_step", &mane::SodaraceTrajectory::finish_step);

  m.def(
      "sodarace_terrain_preset",
      &mane::sodarace_terrain_preset,
      nb::arg("name"),
      nb::arg("course_len") = 30.0f,
      nb::arg("dx") = 0.25f,
      nb::arg("seed") = 0,
      "Build a built-in Sodarace race track ('flat', 'hills', 'bumpy', 'stairs', 'hurdles', 'agility', 'bowl').");
  m.def(
      "sodarace_terrain_from_poet",
      &mane::sodarace_terrain_from_poet,
      nb::arg("poet_terrain"),
      nb::arg("name") = "poet",
      "Convert a MANE POET / Enhanced POET terrain heightfield into a SodaraceTerrain.");
  m.def(
      "sodarace_compile_batch",
      &mane::sodarace_compile_batch,
      nb::arg("creatures"),
      "Pack variable-topology SodaraceCreature list into a zero-copy GPU SodaraceBatch.");
  m.def(
      "sodarace_rollout_batch",
      &mane::sodarace_rollout_batch,
      nb::arg("batch"),
      nb::arg("terrain"),
      nb::arg("config") = mane::SodaraceConfig{},
      "Run single-dispatch Metal GPU rollout across a SodaraceBatch.");
  m.def(
      "sodarace_record",
      &mane::sodarace_record,
      nb::arg("creature"),
      nb::arg("terrain"),
      nb::arg("config") = mane::SodaraceConfig{},
      "Record a full frame-by-frame trajectory for a single SodaraceCreature.");
}
