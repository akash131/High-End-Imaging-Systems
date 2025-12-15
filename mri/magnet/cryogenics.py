"""
Cryogenic System Design for Superconducting MRI Magnets.

Implements thermal modeling, helium boil-off calculations,
and cryocooler integration for zero boil-off (ZBO) systems.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum


class CryogenicStage(Enum):
    """Temperature stages in cryogenic system."""
    STAGE_300K = "ambient"      # Room temperature
    STAGE_80K = "first_stage"   # First cryocooler stage / LN2 shield
    STAGE_40K = "second_stage"  # Second stage (some systems)
    STAGE_4K = "helium_vessel"  # Liquid helium temperature


@dataclass
class HeatLoad:
    """
    Heat load source in the cryogenic system.

    Tracks conductive, radiative, and other heat inputs.
    """

    name: str
    power_watts: float
    temperature_stage: CryogenicStage
    source_type: str = "conductive"  # conductive, radiative, current_lead, etc.

    def scale_by_temperature(self, t_hot: float, t_cold: float,
                            original_temps: Tuple[float, float]) -> float:
        """
        Scale heat load for different temperature conditions.

        For conductive loads: Q ∝ (Thot - Tcold) / (Thot_orig - Tcold_orig)
        For radiative loads: Q ∝ (Thot^4 - Tcold^4) / (Thot_orig^4 - Tcold_orig^4)
        """
        t_hot_orig, t_cold_orig = original_temps

        if self.source_type == "radiative":
            original_factor = t_hot_orig**4 - t_cold_orig**4
            new_factor = t_hot**4 - t_cold**4
        else:  # conductive
            original_factor = t_hot_orig - t_cold_orig
            new_factor = t_hot - t_cold

        if original_factor > 0:
            return self.power_watts * new_factor / original_factor
        return self.power_watts


@dataclass
class ThermalIntercept:
    """
    Thermal radiation shield or heat intercept.
    """

    name: str
    temperature: float  # K
    surface_area: float  # m²
    emissivity: float = 0.05  # MLI-wrapped surface
    num_mli_layers: int = 30

    def radiative_heat_load(self, t_hot: float, t_cold: float) -> float:
        """
        Calculate radiative heat transfer through MLI.

        Uses the Lockheed equation for MLI performance.

        Args:
            t_hot: Hot boundary temperature (K)
            t_cold: Cold boundary temperature (K)

        Returns:
            Heat load in Watts
        """
        sigma = 5.67e-8  # Stefan-Boltzmann constant

        if self.num_mli_layers > 0:
            # MLI effective emissivity (simplified Lockheed correlation)
            # q = C * (Th^4.67 - Tc^4.67) / N + Cr * (Th - Tc) / N
            c_radiation = 1.8e-9  # W/m²/K^4.67
            c_conduction = 1.6e-4  # W/m²/K

            q_per_area = (
                c_radiation * (t_hot**4.67 - t_cold**4.67) / self.num_mli_layers +
                c_conduction * (t_hot - t_cold) / self.num_mli_layers
            )
        else:
            # No MLI - simple radiative transfer
            effective_emissivity = 1 / (1/self.emissivity + 1/self.emissivity - 1)
            q_per_area = sigma * effective_emissivity * (t_hot**4 - t_cold**4)

        return q_per_area * self.surface_area


@dataclass
class CurrentLead:
    """
    Current lead for powering the superconducting magnet.

    Heat load from current leads is significant and depends on
    operating current and lead design.
    """

    current_rating: float  # A
    lead_type: str = "vapor_cooled"  # vapor_cooled, HTS, hybrid
    length: float = 0.5  # m
    cross_section: float = 100e-6  # m² (for copper section)

    # Material properties (copper)
    thermal_conductivity: float = 400  # W/m/K at 300K
    electrical_resistivity: float = 1.7e-8  # Ω·m at 300K

    def heat_load_warm_end(self, current: float, t_warm: float = 300,
                          t_cold: float = 80) -> float:
        """
        Calculate heat load at warm end of current lead.

        For vapor-cooled leads, uses optimized lead formula.

        Args:
            current: Operating current in A
            t_warm: Warm end temperature (K)
            t_cold: Cold end temperature (K)

        Returns:
            Heat load in Watts per lead pair
        """
        if self.lead_type == "vapor_cooled":
            # Optimized vapor-cooled lead: Q = L * I (approximately)
            # L ≈ 47 mW/A for copper leads optimized at 300K to 4.2K
            l_factor = 0.047  # W/A (typical for optimized lead)
            return l_factor * current * 2  # pair of leads

        elif self.lead_type == "HTS":
            # HTS leads have much lower heat load
            # Only Joule heating in copper section
            l_factor = 0.001  # W/A (HTS reduces by ~50x)
            return l_factor * current * 2

        else:  # Conduction-cooled
            # Conduction + Joule heating
            q_cond = self.thermal_conductivity * self.cross_section * \
                     (t_warm - t_cold) / self.length
            q_joule = current**2 * self.electrical_resistivity * \
                      self.length / self.cross_section / 3  # Average heating
            return (q_cond + q_joule) * 2

    def heat_load_cold_end(self, current: float) -> float:
        """Heat load at 4K cold end (from HTS transition or conduction)."""
        if self.lead_type == "HTS":
            # HTS to 4K connection
            return 0.020 * current  # ~20 mW/A typical
        else:
            # Vapor-cooled termination
            return 0.001 * current


class CryocoolerModel:
    """
    Models cryocooler (cold head) performance for ZBO MRI magnets.
    """

    def __init__(self, model: str = "AL600"):
        """
        Initialize cryocooler model.

        Args:
            model: Cryocooler model identifier
        """
        self.model = model
        self._load_performance_data()

    def _load_performance_data(self):
        """Load cryocooler performance curves."""
        # Performance data: (temperature, cooling_capacity) pairs
        # These are typical values for Gifford-McMahon cryocoolers

        if self.model == "AL600":
            # Sumitomo AL600 or similar (large capacity)
            self.first_stage_curve = [
                (40, 45), (50, 50), (60, 55), (70, 58), (80, 60)
            ]
            self.second_stage_curve = [
                (4.0, 1.5), (4.2, 1.7), (5.0, 2.2), (10, 8), (20, 25)
            ]
            self.input_power = 7500  # W

        elif self.model == "RDE418":
            # Smaller cryocooler
            self.first_stage_curve = [
                (40, 25), (50, 30), (60, 33), (70, 35), (80, 37)
            ]
            self.second_stage_curve = [
                (4.0, 1.0), (4.2, 1.2), (5.0, 1.6), (10, 5), (20, 15)
            ]
            self.input_power = 5000  # W

        else:  # Default generic model
            self.first_stage_curve = [(80, 40)]
            self.second_stage_curve = [(4.2, 1.0)]
            self.input_power = 5000

    def cooling_capacity(self, stage: int, temperature: float) -> float:
        """
        Get cooling capacity at specified temperature.

        Args:
            stage: Stage number (1 or 2)
            temperature: Temperature in K

        Returns:
            Cooling capacity in Watts
        """
        if stage == 1:
            curve = self.first_stage_curve
        else:
            curve = self.second_stage_curve

        # Linear interpolation
        temps = [p[0] for p in curve]
        caps = [p[1] for p in curve]

        return np.interp(temperature, temps, caps)

    def coefficient_of_performance(self, stage: int, temperature: float) -> float:
        """Calculate COP = Q_cooling / W_input."""
        q_cool = self.cooling_capacity(stage, temperature)
        return q_cool / self.input_power


class CryogenicSystem:
    """
    Complete cryogenic system for superconducting MRI magnet.

    Manages thermal design, helium inventory, and cooling requirements.
    """

    def __init__(self, magnet_stored_energy_mj: float = 10.0,
                 helium_volume_liters: float = 1500,
                 zero_boil_off: bool = True):
        """
        Initialize cryogenic system.

        Args:
            magnet_stored_energy_mj: Magnet stored energy in MJ
            helium_volume_liters: Liquid helium volume in liters
            zero_boil_off: Whether system is designed for ZBO operation
        """
        self.magnet_energy = magnet_stored_energy_mj * 1e6  # Convert to J
        self.helium_volume = helium_volume_liters
        self.zero_boil_off = zero_boil_off

        # Initialize components
        self.heat_loads: List[HeatLoad] = []
        self.shields: List[ThermalIntercept] = []
        self.current_leads: List[CurrentLead] = []
        self.cryocoolers: List[CryocoolerModel] = []

        # Helium properties
        self.helium_latent_heat = 20.4  # J/g
        self.helium_density = 125  # g/L at 4.2K
        self.helium_specific_heat = 4.5  # J/g/K

        # Setup default configuration
        self._setup_default_configuration()

    def _setup_default_configuration(self):
        """Setup default thermal configuration."""
        # Radiation shields
        self.shields.append(ThermalIntercept(
            name="80K_shield",
            temperature=80,
            surface_area=8.0,  # m²
            emissivity=0.03,
            num_mli_layers=30
        ))

        # Heat loads
        self.heat_loads.extend([
            HeatLoad("support_structure", 0.5, CryogenicStage.STAGE_4K, "conductive"),
            HeatLoad("instrumentation", 0.1, CryogenicStage.STAGE_4K, "conductive"),
            HeatLoad("radiation_80K_to_4K", 0.3, CryogenicStage.STAGE_4K, "radiative"),
        ])

        # Current leads
        self.current_leads.append(CurrentLead(
            current_rating=250,
            lead_type="vapor_cooled" if not self.zero_boil_off else "HTS"
        ))

        # Cryocoolers for ZBO
        if self.zero_boil_off:
            self.cryocoolers.append(CryocoolerModel("AL600"))

    def total_heat_load_4k(self, operating_current: float = 200) -> float:
        """
        Calculate total heat load at 4K stage.

        Args:
            operating_current: Magnet operating current in A

        Returns:
            Total heat load in Watts
        """
        total = 0.0

        # Fixed heat loads
        for load in self.heat_loads:
            if load.temperature_stage == CryogenicStage.STAGE_4K:
                total += load.power_watts

        # Shield radiation
        for shield in self.shields:
            total += shield.radiative_heat_load(shield.temperature, 4.2)

        # Current lead contribution
        for lead in self.current_leads:
            total += lead.heat_load_cold_end(operating_current)

        return total

    def total_heat_load_80k(self, operating_current: float = 200) -> float:
        """Calculate total heat load at 80K stage."""
        total = 0.0

        # Radiation from 300K
        for shield in self.shields:
            if shield.temperature == 80:
                total += shield.radiative_heat_load(300, 80)

        # Current leads
        for lead in self.current_leads:
            total += lead.heat_load_warm_end(operating_current, 300, 80)

        return total

    def helium_boil_off_rate(self, operating_current: float = 200) -> float:
        """
        Calculate liquid helium boil-off rate.

        Args:
            operating_current: Operating current in A

        Returns:
            Boil-off rate in liters per hour
        """
        q_4k = self.total_heat_load_4k(operating_current)

        # Mass flow rate (g/s)
        mass_rate = q_4k / self.helium_latent_heat

        # Convert to liters per hour
        volume_rate = mass_rate / self.helium_density * 3600

        return volume_rate

    def hold_time(self, operating_current: float = 200) -> float:
        """
        Calculate time until helium refill required.

        Args:
            operating_current: Operating current in A

        Returns:
            Hold time in days (inf for ZBO with adequate cooling)
        """
        if self.zero_boil_off:
            # Check if cryocoolers provide adequate cooling
            total_cooling = sum(
                cc.cooling_capacity(2, 4.2) for cc in self.cryocoolers
            )
            q_load = self.total_heat_load_4k(operating_current)

            if total_cooling >= q_load:
                return float('inf')  # True ZBO operation
            else:
                # Partial boil-off
                net_load = q_load - total_cooling
                mass_rate = net_load / self.helium_latent_heat
                volume_rate = mass_rate / self.helium_density * 3600 * 24
                return self.helium_volume / volume_rate

        # Wet magnet
        boil_off = self.helium_boil_off_rate(operating_current)
        if boil_off > 0:
            return self.helium_volume / boil_off / 24
        return float('inf')

    def quench_helium_vaporization(self) -> Dict:
        """
        Calculate helium vaporization during a quench event.

        Returns:
            Dictionary with vaporization data
        """
        # Energy deposited into helium (assume 100% of stored energy)
        energy = self.magnet_energy

        # Mass of helium vaporized
        mass_vaporized = energy / self.helium_latent_heat  # grams
        volume_vaporized = mass_vaporized / self.helium_density  # liters

        # Gas volume at STP (expansion ratio ~750)
        gas_volume_stp = volume_vaporized * 750  # liters

        return {
            'energy_deposited_J': energy,
            'liquid_vaporized_L': volume_vaporized,
            'gas_volume_STP_L': gas_volume_stp,
            'gas_volume_STP_m3': gas_volume_stp / 1000,
        }

    def get_thermal_summary(self, operating_current: float = 200) -> Dict:
        """Get complete thermal system summary."""
        q_4k = self.total_heat_load_4k(operating_current)
        q_80k = self.total_heat_load_80k(operating_current)

        cooling_4k = sum(cc.cooling_capacity(2, 4.2) for cc in self.cryocoolers)
        cooling_80k = sum(cc.cooling_capacity(1, 80) for cc in self.cryocoolers)

        return {
            'heat_load_4K_W': q_4k,
            'heat_load_80K_W': q_80k,
            'cooling_capacity_4K_W': cooling_4k,
            'cooling_capacity_80K_W': cooling_80k,
            'margin_4K': cooling_4k - q_4k,
            'margin_80K': cooling_80k - q_80k,
            'helium_volume_L': self.helium_volume,
            'boil_off_rate_L_hr': self.helium_boil_off_rate(operating_current),
            'hold_time_days': self.hold_time(operating_current),
            'zero_boil_off_capable': cooling_4k >= q_4k,
            'num_cryocoolers': len(self.cryocoolers),
        }
