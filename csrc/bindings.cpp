#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "mane/benchmarks.hpp"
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
}
