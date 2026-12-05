// ElfEarsSMP — SKSE plugin for the "Elf Ears SMP" mod.
// Copyright (C) 2026 Stani83. GPL-3.0-or-later (see LICENSE).
//
// The ear mesh has a kinematic hinge bone per ear ("EESMP Ear R0" / "EESMP Ear L0", at the ear root, identity
// rotation in the head bone's space). FSMP attaches the physics bones of each ear to it and renames the merged
// nodes with a counter prefix ("hdtSSEPhysics_AutoRename_Head_XXXXXXXX EESMP Ear R0"), so Papyrus cannot find
// them by name. This plugin finds every node whose name ends with "EESMP Ear R0/L0" in the actor's 3D and rotates
// it around fixed head-space axes ("up" lifts the tip, "back" swings the tip backwards). FSMP turns the motion of
// the hinge into springy ear motion with the physics values of the mod's XML.
//
// Timing: a worker thread queues one SKSE task per ~15 ms on the main thread while any actor is active. Actor::Update
// is NOT used: SexLab disables it for scene actors, so the twitch would only play after the scene.
//
// Papyrus API (script EESMP_Native, all global native):
//   Function Twitch(Actor akActor, Float afSeconds, Float afStrength)   ; random up-flicks of the ears
//   Function TwitchEx(Actor akActor, Float afSeconds, Float afStrength, Float afSpeed)  ; speed 2 = twice as fast
//   Function StopTwitch(Actor akActor)
//   Function SetEarPose(Actor akActor, Float afUpR, Float afUpL, Float afBackR, Float afBackL)  ; static offset, degrees
//   Int Function GetHingeCount(Actor akActor)   ; hinge nodes found at the last search (-1 = not searched yet)
//   Int Function GetVersion()

#include <RE/Skyrim.h>
#include <SKSE/SKSE.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <cmath>
#include <mutex>
#include <random>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace
{
	constexpr int kVersion = 4;
	constexpr float kPi = 3.14159265f;
	constexpr float kDeg = kPi / 180.0f;

	// Head-space hinge axes (from add_hinge.py, ear mesh EarR5). Positive angle about "up" lifts the tip.
	struct Vec { float x, y, z; };
	constexpr Vec kUp[2] = { { -0.47393f, -0.88056f, 0.0f }, { -0.47379f, 0.88064f, 0.0f } };     // R, L
	constexpr Vec kBack[2] = { { 0.13144f, 0.0f, -0.99132f }, { 0.13209f, 0.0f, 0.99124f } };     // R, L
	constexpr std::string_view kNodeSuffix[2] = { "EESMP Ear R0", "EESMP Ear L0" };

	using M3 = float[3][3];

	void AxisAngle(const Vec& a, float rad, M3& m)
	{
		const float c = std::cos(rad), s = std::sin(rad), t = 1.0f - c;
		m[0][0] = t * a.x * a.x + c;       m[0][1] = t * a.x * a.y - s * a.z; m[0][2] = t * a.x * a.z + s * a.y;
		m[1][0] = t * a.x * a.y + s * a.z; m[1][1] = t * a.y * a.y + c;       m[1][2] = t * a.y * a.z - s * a.x;
		m[2][0] = t * a.x * a.z - s * a.y; m[2][1] = t * a.y * a.z + s * a.x; m[2][2] = t * a.z * a.z + c;
	}

	void Mul(const M3& a, const M3& b, M3& r)
	{
		for (int i = 0; i < 3; ++i)
			for (int j = 0; j < 3; ++j)
				r[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j];
	}

	struct Pulse
	{
		float t = 0, rise = 0, hold = 0, fall = 0, amp[2] = { 0, 0 };
		float Total() const { return rise + hold + fall; }
		float Env() const
		{
			if (t < rise) return 0.5f - 0.5f * std::cos(kPi * t / rise);
			if (t < rise + hold) return 1.0f;
			if (t < rise + hold + fall) return 0.5f + 0.5f * std::cos(kPi * (t - rise - hold) / fall);
			return 0.0f;
		}
	};

	struct State
	{
		// static pose (degrees)
		float poseUp[2] = { 0, 0 }, poseBack[2] = { 0, 0 };
		// twitch generator
		float twitchLeft = 0, twitchTotal = 0, strength = 1, speed = 1, gap = 0;
		bool pulseOn = false;
		Pulse pulse;
		// nodes
		RE::NiAVObject* root = nullptr;
		std::vector<RE::NiPointer<RE::NiAVObject>> nodes[2];
		int hingeCount = -1;
		bool searched = false;
		bool dirty = true;   // nodes need a final write (reset to rest)
	};

	std::mutex g_lock;
	std::unordered_map<RE::FormID, State> g_states;
	std::unordered_map<RE::FormID, int> g_lastCount;   // for logging, guarded by g_lock
	std::atomic<bool> g_any{ false };
	std::mt19937 g_rng{ 0xEE5u };

	float Rand(float a, float b) { return std::uniform_real_distribution<float>(a, b)(g_rng); }

	void Collect(RE::NiAVObject* a_obj, State& a_st, int a_depth)
	{
		if (!a_obj || a_depth > 64) return;
		const char* nm = a_obj->name.c_str();
		if (nm) {
			const std::string_view name(nm);
			for (int e = 0; e < 2; ++e) {
				if (name.size() >= kNodeSuffix[e].size() && name.substr(name.size() - kNodeSuffix[e].size()) == kNodeSuffix[e]) {
					a_st.nodes[e].emplace_back(a_obj);
				}
			}
		}
		if (auto* node = a_obj->AsNode()) {
			for (auto& child : node->GetChildren()) {
				Collect(child.get(), a_st, a_depth + 1);
			}
		}
	}

	void Search(RE::Actor* a_actor, State& a_st)
	{
		a_st.nodes[0].clear();
		a_st.nodes[1].clear();
		a_st.root = a_actor->Get3D(false);
		Collect(a_st.root, a_st, 0);
		a_st.hingeCount = static_cast<int>(a_st.nodes[0].size() + a_st.nodes[1].size());
		a_st.searched = true;
		// log only when the count changes (FSMP adds a renamed copy of the ear bones each time the head is re-attached)
		auto& last = g_lastCount[a_actor->GetFormID()];
		if (last != a_st.hingeCount) {
			SKSE::log::info("{:08X} {}: {} hinge node(s) (was {})", a_actor->GetFormID(), a_actor->GetDisplayFullName(), a_st.hingeCount, last);
			if (last == 0 || a_st.hingeCount <= 4)
				for (int e = 0; e < 2; ++e)
					for (auto& n : a_st.nodes[e])
						SKSE::log::info("  '{}' parent '{}'", n->name.c_str(), n->parent ? n->parent->name.c_str() : "<none>");
			last = a_st.hingeCount;
		}
	}

	bool NodesValid(RE::Actor* a_actor, const State& a_st)
	{
		if (!a_st.searched || a_st.root != a_actor->Get3D(false)) return false;
		for (int e = 0; e < 2; ++e)
			for (auto& n : a_st.nodes[e])
				if (!n || !n->parent) return false;
		return true;
	}

	void StepTwitch(State& a_st, float a_dt, float a_out[2])
	{
		a_out[0] = a_out[1] = 0;
		if (a_st.twitchLeft <= 0) return;
		a_st.twitchLeft -= a_dt;
		const float fade = std::clamp(a_st.twitchLeft / 1.5f, 0.0f, 1.0f);
		if (!a_st.pulseOn) {
			a_st.gap -= a_dt;
			if (a_st.gap <= 0 && a_st.twitchLeft > 0.2f) {
				Pulse p;
				const float k = 1.0f / a_st.speed;
				p.rise = Rand(0.04f, 0.08f) * k;
				p.hold = Rand(0.02f, 0.08f) * k;
				p.fall = Rand(0.10f, 0.18f) * k;
				const float amp = a_st.strength * Rand(3.0f, 7.0f);
				const float r = Rand(0.0f, 1.0f);   // 70 % both ears, 15 % only right, 15 % only left
				p.amp[0] = (r < 0.85f) ? amp * Rand(0.85f, 1.15f) : 0.0f;
				p.amp[1] = (r < 0.70f || r >= 0.85f) ? amp * Rand(0.85f, 1.15f) : 0.0f;
				a_st.pulse = p;
				a_st.pulseOn = true;
			}
		}
		if (a_st.pulseOn) {
			a_st.pulse.t += a_dt;
			const float env = a_st.pulse.Env() * fade;
			a_out[0] = a_st.pulse.amp[0] * env;
			a_out[1] = a_st.pulse.amp[1] * env;
			if (a_st.pulse.t >= a_st.pulse.Total()) {
				a_st.pulseOn = false;
				a_st.gap = Rand(0.10f, 0.55f) / a_st.speed;
			}
		}
	}

	void Apply(State& a_st, const float a_up[2], const float a_back[2])
	{
		for (int e = 0; e < 2; ++e) {
			M3 mu, mb, m;
			AxisAngle(kUp[e], a_up[e] * kDeg, mu);
			AxisAngle(kBack[e], a_back[e] * kDeg, mb);
			Mul(mu, mb, m);
			for (auto& n : a_st.nodes[e]) {
				if (!n) continue;
				for (int i = 0; i < 3; ++i)
					for (int j = 0; j < 3; ++j)
						n->local.rotate.entry[i][j] = m[i][j];
			}
		}
	}

	bool UpdateState(RE::Actor* a_actor, State& st, float a_dt)   // returns true when finished
	{
		if (!a_actor->Get3D(false)) {   // not loaded: let the twitch run out, keep a static pose
			st.twitchLeft -= a_dt;
			return st.twitchLeft <= 0 && st.poseUp[0] == 0 && st.poseUp[1] == 0 && st.poseBack[0] == 0 && st.poseBack[1] == 0;
		}
		if (!NodesValid(a_actor, st)) Search(a_actor, st);
		float tw[2];
		StepTwitch(st, a_dt, tw);
		const float up[2] = { st.poseUp[0] + tw[0], st.poseUp[1] + tw[1] };
		const float back[2] = { st.poseBack[0], st.poseBack[1] };
		const bool idle = st.twitchLeft <= 0 && up[0] == 0 && up[1] == 0 && back[0] == 0 && back[1] == 0;
		if (!idle || st.dirty) {
			Apply(st, up, back);
			st.dirty = !idle;
		}
		return idle;
	}

	std::atomic<bool> g_taskPending{ false };
	std::chrono::steady_clock::time_point g_lastTick{};

	void Tick()   // main thread (SKSE task)
	{
		const auto now = std::chrono::steady_clock::now();
		float dt = std::chrono::duration<float>(now - g_lastTick).count();
		g_lastTick = now;
		if (!std::isfinite(dt) || dt < 0 || dt > 0.1f) dt = 0.016f;
		if (auto* ui = RE::UI::GetSingleton(); ui && ui->GameIsPaused()) dt = 0.0f;
		std::lock_guard lock(g_lock);
		for (auto it = g_states.begin(); it != g_states.end();) {
			auto* actor = RE::TESForm::LookupByID<RE::Actor>(it->first);
			if (!actor || UpdateState(actor, it->second, dt)) {
				it = g_states.erase(it);
			} else {
				++it;
			}
		}
		g_any = !g_states.empty();
	}

	void Worker()
	{
		for (;;) {
			std::this_thread::sleep_for(std::chrono::milliseconds(15));
			if (!g_any.load(std::memory_order_relaxed) || g_taskPending.exchange(true)) continue;
			SKSE::GetTaskInterface()->AddTask([] {
				Tick();
				g_taskPending = false;
			});
		}
	}

	namespace Papyrus
	{
		constexpr auto kScript = "EESMP_Native";

		void TwitchEx(RE::StaticFunctionTag*, RE::Actor* a_actor, float a_seconds, float a_strength, float a_speed)
		{
			if (!a_actor || !(a_seconds > 0)) return;
			std::lock_guard lock(g_lock);
			auto& st = g_states[a_actor->GetFormID()];
			const bool running = st.twitchLeft > 0;
			st.twitchLeft = (std::min)(a_seconds, 120.0f);   // a repeated call only resets the remaining time
			st.twitchTotal = st.twitchLeft;
			st.strength = std::clamp(a_strength, 0.0f, 6.0f);
			st.speed = std::clamp(a_speed, 0.25f, 4.0f);
			if (!running) st.gap = 0;
			st.dirty = true;
			g_any = true;
			SKSE::log::info("Twitch {:08X} {:.1f} s x{:.2f} speed {:.2f}", a_actor->GetFormID(), a_seconds, a_strength, a_speed);
		}

		void Twitch(RE::StaticFunctionTag* a_tag, RE::Actor* a_actor, float a_seconds, float a_strength)
		{
			TwitchEx(a_tag, a_actor, a_seconds, a_strength, 1.0f);
		}

		void StopTwitch(RE::StaticFunctionTag*, RE::Actor* a_actor)
		{
			if (!a_actor) return;
			std::lock_guard lock(g_lock);
			auto it = g_states.find(a_actor->GetFormID());
			if (it != g_states.end()) it->second.twitchLeft = 0;
		}

		void SetEarPose(RE::StaticFunctionTag*, RE::Actor* a_actor, float a_upR, float a_upL, float a_backR, float a_backL)
		{
			if (!a_actor) return;
			std::lock_guard lock(g_lock);
			auto& st = g_states[a_actor->GetFormID()];
			st.poseUp[0] = std::clamp(a_upR, -60.0f, 60.0f);
			st.poseUp[1] = std::clamp(a_upL, -60.0f, 60.0f);
			st.poseBack[0] = std::clamp(a_backR, -60.0f, 60.0f);
			st.poseBack[1] = std::clamp(a_backL, -60.0f, 60.0f);
			st.dirty = true;
			g_any = true;
			SKSE::log::info("SetEarPose {:08X} up {:.1f}/{:.1f} back {:.1f}/{:.1f}", a_actor->GetFormID(), a_upR, a_upL, a_backR, a_backL);
		}

		std::int32_t GetHingeCount(RE::StaticFunctionTag*, RE::Actor* a_actor)
		{
			if (!a_actor) return -1;
			std::lock_guard lock(g_lock);
			auto it = g_states.find(a_actor->GetFormID());
			return it == g_states.end() ? -1 : it->second.hingeCount;
		}

		std::int32_t GetVersion(RE::StaticFunctionTag*) { return kVersion; }

		bool Register(RE::BSScript::IVirtualMachine* a_vm)
		{
			a_vm->RegisterFunction("Twitch", kScript, Twitch);
			a_vm->RegisterFunction("TwitchEx", kScript, TwitchEx);
			a_vm->RegisterFunction("StopTwitch", kScript, StopTwitch);
			a_vm->RegisterFunction("SetEarPose", kScript, SetEarPose);
			a_vm->RegisterFunction("GetHingeCount", kScript, GetHingeCount);
			a_vm->RegisterFunction("GetVersion", kScript, GetVersion);
			return true;
		}
	}

	void OnMessage(SKSE::MessagingInterface::Message* a_msg)
	{
		switch (a_msg->type) {
		case SKSE::MessagingInterface::kDataLoaded:
			g_lastTick = std::chrono::steady_clock::now();
			std::thread(Worker).detach();
			break;
		case SKSE::MessagingInterface::kNewGame:
		case SKSE::MessagingInterface::kPreLoadGame:
			{
				std::lock_guard lock(g_lock);
				g_states.clear();
				g_any = false;
			}
			break;
		default:
			break;
		}
	}
}

extern "C" __declspec(dllexport) constinit SKSE::PluginVersionData SKSEPlugin_Version = [] {
	SKSE::PluginVersionData v;
	v.PluginVersion({ 1, 3, 0, 0 });
	v.PluginName("ElfEarsSMP");
	v.AuthorName("Stani83");
	v.UsesAddressLibrary();
	v.UsesNoStructs();
	return v;
}();

extern "C" __declspec(dllexport) bool SKSEPlugin_Query(const SKSE::QueryInterface* a_skse, SKSE::PluginInfo* a_info)
{
	if (!a_skse || !a_info) {
		return false;
	}
	a_info->infoVersion = SKSE::PluginInfo::kVersion;
	a_info->name = "ElfEarsSMP";
	a_info->version = REL::Version(1, 3, 0, 0).pack();
	return !a_skse->IsEditor();
}

extern "C" __declspec(dllexport) bool SKSEPlugin_Load(const SKSE::LoadInterface* a_skse)
{
	SKSE::Init(a_skse);
	SKSE::log::info("ElfEarsSMP {} loaded", kVersion);

	if (!SKSE::GetPapyrusInterface()->Register(Papyrus::Register)) {
		SKSE::log::error("Papyrus registration failed");
	}
	SKSE::GetMessagingInterface()->RegisterListener(OnMessage);
	return true;
}
